"""Compare topology changes and shape restarts at the same evaluation count."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput
from project.scripts.experiment_store import sha256
from ..v003_topology_ppo.environment import TopologyEnvironment
from ..v005_groupflow_training.validate import selected_cases
from ..v006_annealed_sizing.sizing import evaluate_sizes
from ..v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from ..v007_annealed_reward_ppo.checkpoint import load_refiner


# The geometry interface requires a finite per-call limit.
LP_GUARD_SECONDS = 60.


def endpoints(env, refiner, rounds, seed):
    config = refiner.config
    rng = np.random.default_rng(seed)
    state = env.initial
    yield 0, state, 0.
    move_seconds = 0.
    for step in range(rounds * config.steps_per_episode):
        began = time.perf_counter()
        obs, moves, options = env.choices(state, step, config.steps_per_episode,
                                           config.candidate_limit, rng, lambda: False)
        if not options:
            if step % config.steps_per_episode:
                yield step, state, move_seconds + time.perf_counter() - began
            return
        action, _, _ = refiner.policy.choose(obs, moves, rng)
        _, state = options[action]
        move_seconds += time.perf_counter() - began
        if (step + 1) % config.steps_per_episode == 0:
            yield step + 1, state, move_seconds
            move_seconds = 0.


def evaluate(env, state, refiner, step, seed, score):
    began = time.perf_counter()
    trial = evaluate_sizes(env, state, refiner.config, refiner.annealing,
                           refiner.annealing.lp_trials, math.inf, LP_GUARD_SECONDS, seed + step)
    seconds = time.perf_counter() - began
    if {"timeout", "deadline"} & trial.failure_reasons.keys():
        raise RuntimeError(f"timed out evaluating step {step}")
    measured = score(trial.layout) if trial.layout is not None else {"cost": None, "feasible": False}
    return dict(**measured, proxy=float(trial.cost) if trial.layout is not None else None,
                step=step, same_initial_topology=state.topology == env.initial.topology,
                size_trials=trial.trials, lp_calls=trial.lp_calls, geometry_calls=trial.calls,
                seconds=seconds, failure_reasons=trial.failure_reasons)


def summarize(initial, trials, preparation, move_seconds=0.):
    best = initial
    for trial in trials:
        if trial["proxy"] is not None and trial["proxy"] < best["proxy"] - 1e-12:
            best = trial
    return dict(cost=best["cost"], feasible=best["feasible"], proxy=best["proxy"],
                best_step=best["step"], same_initial_topology=best["same_initial_topology"],
                solve_seconds=preparation + move_seconds + sum(row["seconds"] for row in trials),
                evaluations=len(trials), size_trials=sum(row["size_trials"] for row in trials),
                lp_calls=sum(row["lp_calls"] for row in trials))


def parse_ablation_args(parser, argv):
    parser.add_argument("--internal-data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--sample-seed", type=int, default=20261125)
    parser.add_argument("--blocks", type=int, choices=(21, 40, 60, 80, 101, 120))
    args = parser.parse_args(argv)
    if args.output.exists() or min(args.rounds, args.per_scale) < 1 or min(args.seed, args.sample_seed) < 0:
        parser.error("choose a new output, positive counts and nonnegative seeds")
    return args


def run_ablation(args, refiner, cases, *, initial_label="groupflow", sizing_checkpoint=None):
    from iccad2026_evaluate import compute_total_score, evaluate_solution

    records = []
    for shard_id, index in selected_cases(cases.data, args.per_scale, args.sample_seed):
        shard = cases.data.records[shard_id]
        if args.blocks is not None and shard["blocks"] != args.blocks:
            continue
        inputs, reference = cases.solve_inputs(shard_id, index)
        n, areas, b2b, p2b, pins, flags, _ = inputs
        metrics = cases.data.shards[shard_id][6][index].reshape(-1)
        baseline = dict(area_baseline=float(metrics[0]), hpwl_baseline=float(metrics[-2] + metrics[-1]))

        def score(layout):
            scored = evaluate_solution(dict(positions=layout.tolist(), runtime=1.), baseline,
                                       flags, b2b, p2b, pins, areas, reference, median_runtime=1.)
            return dict(cost=scored.cost, feasible=scored.is_feasible)

        started = time.perf_counter()
        initial = cases.initial(inputs)
        stage_one = time.perf_counter() - started
        layout = np.asarray(initial.layout)
        env = TopologyEnvironment(ProblemInput.from_solve(*inputs), layout,
                                  refiner.config.extend_factor, initial.topology)
        preparation = time.perf_counter() - started
        initial_result = dict(**score(layout), proxy=float(env.objective.measure(layout)[0]),
                              step=0, same_initial_topology=True)
        topology, restarts = [], []
        move_seconds = 0.
        for step, state, elapsed in endpoints(env, refiner, args.rounds, args.seed):
            move_seconds += elapsed
            trial = evaluate(env, state, refiner, step, args.seed, score)
            topology.append(trial)
            restarts.append(evaluate(env, env.initial, refiner, step, args.seed, score)
                            if step else trial)
        results = {
            initial_label: summarize(initial_result, [], stage_one),
            "fixed_once": summarize(initial_result, restarts[:1], preparation),
            "fixed_restarts": summarize(initial_result, restarts, preparation),
            "ppo": summarize(initial_result, topology, preparation, move_seconds),
        }
        records.append(dict(blocks=n, layout_index=index, shard_sha256=shard["sha256"],
                            moves=topology[-1]["step"], results=results,
                            topology_trials=topology, fixed_trials=restarts))
        print(json.dumps(dict(case=len(records), blocks=n, index=index, moves=topology[-1]["step"],
                              costs={name: row["cost"] for name, row in results.items()},
                              winner_step=results["ppo"]["best_step"]), allow_nan=False), flush=True)

    aggregate = {}
    for name in records[0]["results"]:
        results = [row["results"][name] for row in records]
        aggregate[name] = dict(cost=compute_total_score([r["cost"] for r in results],
                                                      [r["blocks"] for r in records]),
                               feasible=sum(r["feasible"] for r in results),
                               **{key: sum(r[key] for r in results) for key in
                                  ("solve_seconds", "evaluations", "size_trials", "lp_calls")})
    report = dict(source=cases.source, checkpoint_sha256=sha256(args.checkpoint),
                  config=asdict(refiner.config), annealing=asdict(refiner.annealing),
                  rounds=args.rounds, seed=args.seed, sample_seed=args.sample_seed,
                  per_scale=args.per_scale, blocks=args.blocks, lp_guard_seconds=LP_GUARD_SECONDS,
                  runtime_factor=1., aggregate=aggregate, records=records)
    if sizing_checkpoint is not None:
        report["sizing_checkpoint_sha256"] = sha256(sizing_checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(aggregate, allow_nan=False), flush=True)


def main(argv=None):
    args = parse_ablation_args(argparse.ArgumentParser(description=__doc__), argv)
    refiner = load_refiner(args.checkpoint)
    run_ablation(args, refiner, LazyGroupFlowCases(args.internal_data, "validation"))


if __name__ == "__main__":
    main()
