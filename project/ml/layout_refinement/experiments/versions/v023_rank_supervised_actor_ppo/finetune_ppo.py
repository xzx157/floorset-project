"""Fine-tune a rank-supervised v3 Actor with the marginal graph reward."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import (
    PPOTrainer,
)
from project.ml.layout_refinement.experiments.versions.v018_graph_ppo.rollout import (
    graph_rollout,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    DATA_ROOT,
    DEFAULT_PERTURB_STEPS,
    PROJECT,
    REFERENCE_MODEL,
    ReferenceGraphCases,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    evaluate_node,
    load_reference_model,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.guide import (
    StructuralGuide,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
    marginal_reward,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.train import (
    prepare_case,
)
from project.scripts.experiment_store import sha256


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--graphs-per-update", type=int, default=2)
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--perturb-steps", type=int, nargs="+", default=DEFAULT_PERTURB_STEPS)
    parser.add_argument("--fast-scores", type=int, default=256)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--lp-trials", type=int, default=4)
    parser.add_argument("--geometry-seconds", type=float, default=60.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--learning-rate", type=float, default=.0003)
    parser.add_argument("--entropy", type=float, default=.01)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args(argv)
    if min(args.updates, args.graphs_per_update, args.per_scale, args.fast_scores, args.proposals, args.lp_trials) < 1:
        parser.error("counts must be positive")
    if args.updates < 2 or args.graphs_per_update < 2:
        parser.error("use at least 2 updates and 2 graphs per update")
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    output.mkdir(parents=True)
    policy = Policy.load(args.init_checkpoint)
    if policy.metadata.get("groupflow_used") is not False:
        raise ValueError("PPO fine-tuning requires a reference-only Actor")
    reference_model = load_reference_model(args.reference_model)
    guide = StructuralGuide(policy, reference_model)
    guide.annealing = guide.annealing.__class__(proposals=args.proposals, lp_trials=args.lp_trials)
    trainer = PPOTrainer(policy, args.seed, rate=args.learning_rate, entropy=args.entropy)
    cases = ReferenceGraphCases(
        args.data,
        "training",
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=args.perturb_steps,
        sample_seed=args.seed,
    )
    rng = np.random.default_rng(args.seed)
    metadata = dict(
        policy.metadata,
        training_version="v023_rank_supervised_actor_ppo",
        actor_training="post_sizing_ranking_then_marginal_ppo",
        groupflow_used=False,
        parent_sha256=sha256(args.init_checkpoint),
        reference_model_sha256=sha256(args.reference_model),
        data_source=cases.source,
        seed=args.seed,
        learning_rate=args.learning_rate,
        entropy=args.entropy,
        fast_scores=args.fast_scores,
        source_sha256={
            path.name: sha256(path)
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
    )
    policy.save(output / "initial.npz", metadata)
    history = []
    cursor = 0
    graphs = 0
    for update in range(1, args.updates + 1):
        started = time.perf_counter()
        batch, rows = [], []
        for _ in range(args.graphs_per_update):
            case = None
            for _attempt in range(8):
                try:
                    case = cases.case_at(cursor, rng)
                except RejectedCase:
                    cursor += 1
                    continue
                cursor += 1
                break
            if case is None:
                raise RuntimeError("failed to materialize a fine-tuning case")
            env, _, baseline_cost, initial = prepare_case(
                case,
                guide,
                base_seed=args.seed + graphs,
                geometry_seconds=args.geometry_seconds,
                per_call_seconds=args.per_lp_seconds,
                lp_limit=args.lp_trials,
            )
            path, graph = graph_rollout(
                env,
                guide,
                args.fast_scores,
                rng,
                stochastic=True,
                proposal_seed=int(rng.integers(2**31 - 1)),
            )
            if not path:
                raise RuntimeError("graph produced no ranking transitions")
            raw_nodes = guide.raw_shortlist(env, guide.config.finalists)
            actor_nodes = guide._shortlist(env, guide.config.finalists)
            records = []
            raw_records, actor_records = [], []
            for node in raw_nodes:
                raw_records.append(
                    evaluate_node(
                        case,
                        env,
                        guide,
                        node,
                        base_seed=args.seed + graphs,
                        geometry_seconds=args.geometry_seconds,
                        per_call_seconds=args.per_lp_seconds,
                        lp_limit=args.lp_trials,
                        include_official=False,
                    )
                )
            for node in actor_nodes:
                actor_records.append(
                    evaluate_node(
                        case,
                        env,
                        guide,
                        node,
                        base_seed=args.seed + graphs,
                        geometry_seconds=args.geometry_seconds,
                        per_call_seconds=args.per_lp_seconds,
                        lp_limit=args.lp_trials,
                        include_official=False,
                    )
                )
            raw_best = min([baseline_cost] + [record["cost"] for record in raw_records if record["layout"] is not None])
            actor_best = min([baseline_cost] + [record["cost"] for record in actor_records if record["layout"] is not None])
            reward = marginal_reward(raw_best, actor_best)
            path[-1].reward = reward
            batch.append((path, 0.))
            rows.append(
                dict(
                    group=case.group,
                    blocks=case.blocks,
                    raw_best=raw_best,
                    actor_best=actor_best,
                    reward=reward,
                    new_lp_calls=initial["new_lp_calls"]
                    + sum(record["new_lp_calls"] for record in raw_records + actor_records),
                    **graph,
                )
            )
            graphs += 1
        evidence = trainer.update(batch, epochs=2, batch_size=128, gamma=1., gae_lambda=1.)
        row = dict(update=update, **evidence, graphs=rows, mean_reward=float(np.mean([item["reward"] for item in rows])), seconds=time.perf_counter() - started)
        history.append(row)
        with (output / "training.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        policy.save(output / f"ppo_u{update:03d}.npz", dict(metadata, updates=update, graphs=graphs))
        print(json.dumps({key: value for key, value in row.items() if key != "graphs"}), flush=True)
    final = dict(metadata, updates=args.updates, graphs=graphs)
    policy.save(output / "final.npz", final)
    report = dict(metadata=final, checkpoint_sha256=sha256(output / "final.npz"), history=history)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"checkpoint": str(output / "final.npz"), "graphs": graphs}), flush=True)


if __name__ == "__main__":
    main()
