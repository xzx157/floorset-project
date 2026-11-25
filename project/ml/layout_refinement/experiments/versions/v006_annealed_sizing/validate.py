"""Matched fixed-topology and end-to-end sizing benchmarks on internal validation."""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.geometry import InputObjective, ProblemInput
from project.ml.layout_refinement.search import SearchBudget, TopologyRefiner
from project.scripts.experiment_store import sha256
from ..v003_topology_ppo.ecbl import Incompatible
from ..v003_topology_ppo.environment import TopologyEnvironment
from ..v003_topology_ppo.sizing import evaluate_sizes as greedy_sizes
from ..v005_groupflow_training.cases import GroupFlowCases
from ..v005_groupflow_training.validate import selected_cases
from .search import AnnealedTopologyRefiner
from .sizing import evaluate_sizes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--sample-seed", type=int, default=20261125)
    parser.add_argument("--fixed-seconds", type=float, default=2.)
    parser.add_argument("--seconds", type=float, default=10.)
    args = parser.parse_args(argv)
    if args.output.exists() or args.per_scale < 1 or args.sample_seed < 0:
        parser.error("choose a new output, positive per-scale count and nonnegative seed")
    if not all(math.isfinite(t) and t > 0 for t in (args.seconds, args.fixed_seconds)):
        parser.error("time budgets must be positive and finite")

    cases = GroupFlowCases(args.internal_data, "validation")
    from iccad2026_evaluate import compute_total_score, evaluate_solution

    greedy = TopologyRefiner.from_checkpoint(args.checkpoint)
    annealed = AnnealedTopologyRefiner(greedy.policy, greedy.config)
    budget = replace(SearchBudget(), max_seconds=args.seconds)
    records = []
    for shard_id, index in selected_cases(cases.data, args.per_scale, args.sample_seed):
        inputs, reference = cases.solve_inputs(shard_id, index)
        n, areas, b2b, p2b, pins, flags, _ = inputs
        start = time.perf_counter()
        initial = cases.initial(inputs)
        handoff = time.perf_counter()
        problem = ProblemInput.from_solve(*inputs)
        stage_one, handoff_seconds = handoff - start, time.perf_counter() - handoff
        initial_layout = np.asarray(initial.layout)
        base_proxy = InputObjective(problem).measure(initial_layout)[0]
        outputs = {"groupflow": (initial_layout, stage_one, {"proxy": base_proxy})}

        start = time.perf_counter()
        try:
            env = TopologyEnvironment(problem, initial_layout, greedy.config.extend_factor, initial.topology)
        except Incompatible:
            env = None
        preparation_seconds = time.perf_counter() - start
        for label in ("greedy_fixed", "annealed_fixed"):
            start = time.perf_counter()
            stop = start + args.fixed_seconds
            if env is None:
                result = None
            elif label == "greedy_fixed":
                result = greedy_sizes(env, env.initial, greedy.config, budget.max_geometry_calls,
                                      stop, budget.geometry_max_seconds, budget.seed)
            else:
                result = evaluate_sizes(env, env.initial, greedy.config, annealed.annealing,
                                        budget.max_geometry_calls, stop, budget.geometry_max_seconds, budget.seed)
            seconds = stage_one + handoff_seconds + preparation_seconds + time.perf_counter() - start
            layout, proxy = (result.layout, result.cost) if result and result.cost < base_proxy else (
                initial_layout, base_proxy)
            stats = {"proxy": proxy, "size_trials": result.trials if result else 0,
                     "lp_calls": result.lp_calls if result else 0}
            if label == "annealed_fixed" and result:
                stats.update({k: getattr(result, k) for k in
                              ("units", "visited_units", "scored_proposals", "uphill_moves")})
            outputs[label] = layout, seconds, stats

        for label, refiner in (("greedy_ppo", greedy), ("annealed_ppo", annealed)):
            start = time.perf_counter()
            result = refiner.refine(problem, initial, budget)
            seconds = stage_one + handoff_seconds + time.perf_counter() - start
            stats = {k: getattr(result, k) for k in
                     ("steps", "episodes", "evaluations", "size_trials", "lp_calls", "stop_reason")}
            stats.update(proxy=result.best_cost, **result.diagnostics.get("annealing", {}))
            outputs[label] = result.layout, seconds, stats

        metrics = cases.data.shards[shard_id][6][index].reshape(-1)
        baseline = dict(area_baseline=float(metrics[0]), hpwl_baseline=float(metrics[-2] + metrics[-1]))
        results = {}
        for label, (layout, seconds, stats) in outputs.items():
            score = evaluate_solution(dict(positions=layout.tolist(), runtime=1.), baseline, flags,
                                      b2b, p2b, pins, areas, reference, median_runtime=1.)
            size_edits = int((~np.isclose(layout[:, 2:], initial_layout[:, 2:], rtol=1e-10,
                                          atol=1e-10)).any(axis=1).sum())
            results[label] = dict(cost=score.cost, feasible=score.is_feasible, seconds=seconds,
                                  changed_sizes=size_edits, **stats)
        records.append(dict(blocks=n, shard_sha256=cases.data.records[shard_id]["sha256"],
                            index=index, results=results))
        print(json.dumps(dict(case=len(records), blocks=n, results=results), allow_nan=False), flush=True)

    blocks = [r["blocks"] for r in records]
    aggregate = {}
    for method in records[0]["results"]:
        rows = [r["results"][method] for r in records]
        deltas = [r["cost"] - record["results"]["groupflow"]["cost"] for r, record in zip(rows, records)]
        aggregate[method] = dict(
            feasible=sum(row["feasible"] for row in rows),
            cost=compute_total_score([row["cost"] for row in rows], blocks),
            seconds=sum(row["seconds"] for row in rows),
            improved=sum(delta < -1e-7 for delta in deltas),
            worsened=sum(delta > 1e-7 for delta in deltas),
            blocks_resized=sum(row["changed_sizes"] for row in rows),
            max_blocks_resized=max(row["changed_sizes"] for row in rows),
            **{key: sum(row.get(key, 0) for row in rows) for key in
               ("size_trials", "lp_calls", "units", "visited_units", "scored_proposals", "uphill_moves")},
        )
    summary = dict(source=cases.source, annealing=asdict(annealed.annealing), fixed_seconds=args.fixed_seconds,
                   inference_budget=asdict(budget), config=asdict(greedy.config),
                   per_scale=args.per_scale, sample_seed=args.sample_seed, runtime_factor=1.,
                   checkpoint_sha256=sha256(args.checkpoint), records=records, aggregate=aggregate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(aggregate, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
