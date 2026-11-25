"""Compare the adapted and parent policies with the same sizing evaluator."""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput
from project.scripts.experiment_store import sha256
from ..v003_topology_ppo.ecbl import Incompatible
from ..v003_topology_ppo.environment import TopologyEnvironment
from ..v003_topology_ppo.ppo import Policy
from ..v003_topology_ppo.search import SearchBudget
from ..v005_groupflow_training.validate import selected_cases
from ..v006_annealed_sizing.search import AnnealedTopologyRefiner
from ..v006_annealed_sizing.sizing import evaluate_sizes
from .cases import LazyGroupFlowCases
from .checkpoint import load_refiner


def fixed_topology(problem, initial_layout, config, annealing, budget):
    started = time.perf_counter()
    try:
        env = TopologyEnvironment(problem, initial_layout, config.extend_factor)
    except Incompatible:
        return initial_layout, dict(stop_reason="unrepresentable_initial", evaluations=0,
                                    size_trials=0, lp_calls=0, steps=0)
    cost = env.objective.measure(initial_layout)[0]
    result = evaluate_sizes(env, env.initial, config, annealing, budget.max_geometry_calls,
                            started + budget.max_seconds, budget.geometry_max_seconds, budget.seed)
    better = result.layout is not None and result.cost < cost
    return (result.layout if better else initial_layout), dict(
        proxy=result.cost if better else cost, evaluations=1, size_trials=result.trials,
        lp_calls=result.lp_calls, steps=0,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-data", type=Path, required=True)
    parser.add_argument("--old-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--sample-seed", type=int, default=20261125)
    args = parser.parse_args(argv)
    if args.output.exists() or args.per_scale < 1 or args.sample_seed < 0:
        parser.error("choose a new output, positive per-scale count and nonnegative sample seed")
    if args.seconds <= 0 or not math.isfinite(args.seconds):
        parser.error("seconds must be positive and finite")

    adapted = load_refiner(args.checkpoint)
    annealing, config = adapted.annealing, adapted.config
    budget = replace(SearchBudget(), max_seconds=args.seconds)
    policies = {
        "old_ppo": AnnealedTopologyRefiner(Policy.load(args.old_checkpoint), config, annealing=annealing),
        "new_ppo": adapted,
    }
    cases = LazyGroupFlowCases(args.internal_data, "validation")
    from iccad2026_evaluate import compute_total_score, evaluate_solution

    records = []
    for shard_id, index in selected_cases(cases.data, args.per_scale, args.sample_seed):
        inputs, reference = cases.solve_inputs(shard_id, index)
        n, areas, b2b, p2b, pins, flags, _ = inputs
        started = time.perf_counter()
        initial = cases.initial(inputs)
        stage_one_seconds = time.perf_counter() - started
        started = time.perf_counter()
        problem = ProblemInput.from_solve(*inputs)
        handoff_seconds = time.perf_counter() - started
        initial_layout = np.asarray(initial.layout)
        outputs = {"groupflow": (initial_layout, stage_one_seconds, {})}

        started = time.perf_counter()
        layout, stats = fixed_topology(problem, initial_layout, config, annealing, budget)
        outputs["fixed_topology"] = (layout, time.perf_counter() - started + handoff_seconds, stats)
        for label, refiner in policies.items():
            start = time.perf_counter()
            result = refiner.refine(problem, initial, budget)
            elapsed = time.perf_counter() - start + handoff_seconds
            stats = {key: getattr(result, key) for key in
                     ("evaluations", "size_trials", "lp_calls", "steps", "episodes", "stop_reason")}
            outputs[label] = (result.layout, elapsed, dict(stats, proxy=result.best_cost))

        metrics = cases.data.shards[shard_id][6][index].reshape(-1)
        baseline = dict(area_baseline=float(metrics[0]), hpwl_baseline=float(metrics[-2] + metrics[-1]))
        results = {}
        for label, (layout, seconds, stats) in outputs.items():
            score = evaluate_solution(dict(positions=layout.tolist(), runtime=1.), baseline, flags,
                                      b2b, p2b, pins, areas, reference, median_runtime=1.)
            results[label] = dict(cost=score.cost, feasible=score.is_feasible,
                                  solve_seconds=seconds + (0. if label == "groupflow" else stage_one_seconds),
                                  differs_from_fixed=not np.array_equal(layout, outputs["fixed_topology"][0]),
                                  **stats)
        records.append(dict(blocks=n, shard_sha256=cases.data.records[shard_id]["sha256"],
                            layout_index=index, results=results))
        print(json.dumps(dict(case=len(records), blocks=n,
                              costs={label: item["cost"] for label, item in results.items()}),
                         allow_nan=False), flush=True)

    aggregate = {}
    blocks = [r["blocks"] for r in records]
    for label in records[0]["results"]:
        rows = [r["results"][label] for r in records]
        aggregate[label] = dict(cost=compute_total_score([r["cost"] for r in rows], blocks),
                                feasible=sum(r["feasible"] for r in rows),
                                solve_seconds=sum(r["solve_seconds"] for r in rows),
                                differs_from_fixed=sum(r["differs_from_fixed"] for r in rows),
                                lp_calls=sum(r.get("lp_calls", 0) for r in rows),
                                size_trials=sum(r.get("size_trials", 0) for r in rows))
    report = dict(source=cases.source, checkpoint_sha256=sha256(args.checkpoint),
                  old_checkpoint_sha256=sha256(args.old_checkpoint), annealing=asdict(annealing),
                  config=asdict(config), budget=asdict(budget), per_scale=args.per_scale,
                  sample_seed=args.sample_seed, runtime_factor=1., records=records, aggregate=aggregate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(aggregate, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
