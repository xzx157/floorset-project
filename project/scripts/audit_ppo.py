"""Audit frozen PPO policies on internal data; never train or replace a solver.

Run from the repository root with ``python -B -m project.scripts.audit_ppo``.
The output is a new local JSON file. Official reference metrics are used only
after solving, for diagnostics, and are never passed to the policy or geometry.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.environment import STATE_FEATURES, TopologyEnvironment
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ppo import Policy, PPOTrainer, Transition
from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import selected_cases
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.checkpoint import load_refiner
from project.ml.layout_refinement.experiments.versions.v008_sizing_first.topology_ablation import evaluate, summarize


ROOT = Path(__file__).resolve().parents[2]
REFINEMENT = ROOT / "project/ml/layout_refinement"
CHECKPOINT_NAMES = (
    "v005_reference_formal_20261123",
    "v005_groupflow_formal_20261123",
    "v007_groupflow_annealed_20261123",
)


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return None
    return dict(count=len(a), mean=float(a.mean()), min=float(a.min()),
                max=float(a.max()), median=float(np.median(a)))


def checkpoint_audit(policies):
    records = {}
    for name, policy in policies.items():
        history = policy.metadata["history"]
        records[name] = dict(
            parameter_count=sum(v.size for v in policy.parameters.values()),
            updates=len(history),
            counts={key: sum(row.get(key, 0) for row in history) for key in
                    ("cases", "transitions", "evaluations", "lp_calls", "size_trials")},
            missing_count_fields=[key for key in ("lp_calls", "size_trials")
                                  if not all(key in row for row in history)],
            clipped_fraction=stats([row["clipped_fraction"] for row in history]),
            value_mse=stats([row["value_mse"] for row in history]),
            mean_trajectory_reward=stats([row["mean_trajectory_reward"] for row in history
                                          if "mean_trajectory_reward" in row]),
            max_sampled_blocks_per_update=[row.get("max_blocks") for row in history],
            search_config=policy.metadata["search_config"],
        )
    return records


def archive_audit(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    pair_counts = Counter()
    noise, per_case = [], []
    for record in data["records"]:
        trials = record["topology_trials"]
        initial = trials[0]
        for trial in trials[1:]:
            if trial["proxy"] is not None:
                pair_counts["endpoints"] += 1
                pair_counts["proxy_better_than_initial"] += int(trial["proxy"] < initial["proxy"] - 1e-9)
                pair_counts["official_better_than_initial"] += int(trial["cost"] < initial["cost"] - 1e-9)
        for family in (trials, record["fixed_trials"]):
            valid = [t for t in family if t["proxy"] is not None]
            for i, first in enumerate(valid):
                for second in valid[i + 1:]:
                    dp, dc = first["proxy"] - second["proxy"], first["cost"] - second["cost"]
                    if abs(dp) > 1e-9 and abs(dc) > 1e-9:
                        pair_counts["non_tied_pairs"] += 1
                        pair_counts["rank_disagreements"] += int(dp * dc < 0)
        costs = [t["proxy"] for t in record["fixed_trials"] if t["proxy"] is not None]
        noise.append(float(np.std(costs)))
        per_case.append(dict(blocks=record["blocks"], layout_index=record["layout_index"],
                             fixed_restart_proxy_std=float(np.std(costs)),
                             best_ppo_step=record["results"]["ppo"]["best_step"]))
    counts = Counter(record["blocks"] for record in data["records"])
    weights = {n: count * math.exp((n - max(counts)) / 12) for n, count in counts.items()}
    total = sum(weights.values())
    return dict(path=str(path.relative_to(ROOT)), sha256=fingerprint(path),
                aggregate=data["aggregate"], pair_counts=dict(pair_counts),
                score_weight_by_blocks={str(n): w / total for n, w in weights.items()},
                fixed_restart_proxy_std=stats(noise), per_case=per_case)


def gradient_audit(policy):
    """Central differences for every parameter in both clipped and active branches."""
    rng = np.random.default_rng(921)
    state = rng.normal(size=len(STATE_FEATURES))
    moves = rng.normal(size=(8, policy.parameters["actor_w"].shape[0]))
    trainer = PPOTrainer(policy)
    errors = []
    for advantage, ratio in ((.7, 1.), (-.7, 1.), (.7, 1.5), (-.7, .5)):
        selected = 2
        old_logp = float(policy.distribution(moves)[1][selected] - math.log(ratio))
        transition = Transition(state, moves, selected, old_logp, policy.value(state), .1)
        target = -.3
        grads = {key: np.zeros_like(value) for key, value in policy.parameters.items()}
        trainer._gradient(grads, transition, advantage, target)

        def loss():
            _, logp, prob = policy.distribution(moves)
            current_ratio = math.exp(float(logp[selected]) - old_logp)
            surrogate = min(current_ratio * advantage,
                            np.clip(current_ratio, 1 - trainer.clip, 1 + trainer.clip) * advantage)
            return (-surrogate + trainer.entropy * float(prob @ logp)
                    + .25 * (policy.value(state) - target) ** 2)

        maximum = 0.
        for key, array in policy.parameters.items():
            for index in np.ndindex(array.shape):
                original = array[index]
                try:
                    array[index] = original + 1e-6
                    high = loss()
                    array[index] = original - 1e-6
                    low = loss()
                finally:
                    array[index] = original
                maximum = max(maximum, abs((high - low) / 2e-6 - grads[key][index]))
        errors.append(dict(advantage=advantage, ratio=ratio, max_absolute_error=maximum))
    return errors


def trace_case(env, refiner, policies, mode, rounds, seed, score=None):
    config = refiner.config
    rng = np.random.default_rng(seed)
    state = env.initial
    metrics = {name: {key: [] for key in ("normalized_entropy", "max_probability", "kl_to_uniform",
                                         "total_variation_to_uniform")}
               for name in policies}
    counters = Counter()
    selected_types = Counter()
    trials = [evaluate(env, state, refiner, 0, seed, score)] if score else []
    move_seconds = 0.
    for step in range(rounds * config.steps_per_episode):
        began = time.perf_counter()
        obs, moves, options = env.choices(state, step, config.steps_per_episode,
                                          config.candidate_limit, rng, lambda: False)
        if not options:
            break
        counters["menus"] += 1
        counters["raw_edits"] += len(state.topology.edits(env.problem))
        counters["menu_entries"] += len(options)
        for name, policy in policies.items():
            _, logp, prob = policy.distribution(moves)
            entropy = -float(prob @ logp)
            metrics[name]["normalized_entropy"].append(entropy / math.log(len(options)) if len(options) > 1 else 1.)
            metrics[name]["max_probability"].append(float(prob.max()))
            metrics[name]["kl_to_uniform"].append(math.log(len(options)) - entropy)
            metrics[name]["total_variation_to_uniform"].append(float(np.abs(prob - 1 / len(options)).sum() / 2))
        if mode == "uniform":
            action = int(rng.choice(len(options), p=np.full(len(options), 1 / len(options))))
        else:
            action, _, _ = refiner.policy.choose(obs, moves, rng)
        edit, candidate = options[action]
        selected_types[edit[0]] += 1
        counters["unchanged_raw_geometry"] += int(np.allclose(state.raw, candidate.raw, atol=1e-9, rtol=0.))
        state = candidate
        move_seconds += time.perf_counter() - began
        if score and (step + 1) % config.steps_per_episode == 0:
            trials.append(evaluate(env, state, refiner, step + 1, seed, score))
    return dict(counters=dict(counters), selected_types=dict(selected_types),
                policy_metrics={name: {key: stats(value) for key, value in row.items()}
                                for name, row in metrics.items()},
                move_seconds=move_seconds, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-data", type=Path, default=ROOT / "project/ml/initial_placement/data/transformer")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--sample-seed", type=int, default=20261125)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--geometry", action="store_true", help="also compare PPO and uniform with the same full geometry budgets")
    args = parser.parse_args()
    if args.output.exists() or min(args.rounds, args.per_scale) < 1 or min(args.seed, args.sample_seed) < 0:
        parser.error("choose a new output, positive counts and nonnegative seeds")
    policies = {name: Policy.load(REFINEMENT / "checkpoints" / (name + ".npz")) for name in CHECKPOINT_NAMES}
    refiner = load_refiner(REFINEMENT / "checkpoints" / (CHECKPOINT_NAMES[-1] + ".npz"))
    cases = LazyGroupFlowCases(args.internal_data, "validation")
    report = dict(settings=vars(args).copy(), source=cases.source,
                  timing_note="Measured seconds include diagnostic instrumentation; costs use RuntimeFactor=1.",
                  checkpoints=checkpoint_audit(policies),
                  gradient_audit=gradient_audit(refiner.policy),
                  checkpoint_sha256={name: fingerprint(REFINEMENT / "checkpoints" / (name + ".npz")) for name in policies},
                  archives={folder: archive_audit(REFINEMENT / "experiments/benchmarks" / folder / "internal_24.json")
                            for folder in ("topology-no-time-limit-20261123", "pretrained-direct-20261123")},
                  source_sha256={str(path.relative_to(ROOT)): fingerprint(path) for path in (
                      Path(__file__).resolve(),
                      REFINEMENT / "experiments/versions/v003_topology_ppo/ppo.py",
                      REFINEMENT / "experiments/versions/v003_topology_ppo/environment.py")},
                  records=[])
    from iccad2026_evaluate import compute_total_score, evaluate_solution

    for shard_id, index in selected_cases(cases.data, args.per_scale, args.sample_seed):
        inputs, reference = cases.solve_inputs(shard_id, index)
        n, areas, b2b, p2b, pins, flags, _ = inputs
        raw_metrics = cases.data.shards[shard_id][6][index].reshape(-1)
        baseline = dict(area_baseline=float(raw_metrics[0]), hpwl_baseline=float(raw_metrics[-2] + raw_metrics[-1]))

        def score(layout):
            measured = evaluate_solution(dict(positions=layout.tolist(), runtime=1.), baseline,
                                         flags, b2b, p2b, pins, areas, reference, median_runtime=1.)
            return dict(cost=measured.cost, feasible=measured.is_feasible)

        began = time.perf_counter()
        initial = cases.initial(inputs)
        env = TopologyEnvironment(ProblemInput.from_solve(*inputs), np.asarray(initial.layout),
                                  refiner.config.extend_factor, initial.topology)
        preparation = time.perf_counter() - began
        initial_result = dict(**score(np.asarray(initial.layout)), proxy=float(env.objective.measure(np.asarray(initial.layout))[0]),
                              step=0, same_initial_topology=True)
        record = dict(blocks=n, layout_index=index, shard_sha256=cases.data.records[shard_id]["sha256"], traces={})
        for mode in ("ppo", "uniform"):
            trace = trace_case(env, refiner, policies, mode, args.rounds, args.seed, score if args.geometry else None)
            if args.geometry:
                trace["result"] = summarize(initial_result, trace["trials"], preparation, trace["move_seconds"])
            record["traces"][mode] = trace
        report["records"].append(record)
        print(json.dumps(dict(case=len(report["records"]), blocks=n, index=index,
                              results={mode: row.get("result") for mode, row in record["traces"].items()})), flush=True)
    if args.geometry:
        report["aggregate"] = {mode: dict(cost=compute_total_score(
            [row["traces"][mode]["result"]["cost"] for row in report["records"]],
            [row["blocks"] for row in report["records"]]),
            **{key: sum(row["traces"][mode]["result"][key] for row in report["records"])
               for key in ("lp_calls", "evaluations", "solve_seconds")}) for mode in ("ppo", "uniform")}
    report["settings"] = {key: str(value) if isinstance(value, Path) else value for key, value in report["settings"].items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(dict(output=str(args.output), aggregate=report.get("aggregate")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
