"""Compare PPO checkpoints on the same audited internal validation starts."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.search import SearchBudget, TopologyRefiner
from project.scripts.experiment_store import sha256
from .cases import GroupFlowCases


def selected_cases(data, per_scale, seed):
    pools = {n: [] for n in (21, 40, 60, 80, 101, 120)}
    for shard_id, index in data.indices:
        blocks = data.records[shard_id]["blocks"]
        if blocks in pools:
            pools[blocks].append((shard_id, index))
    rng = np.random.default_rng(seed)
    for blocks, pool in pools.items():
        if len(pool) < per_scale:
            raise ValueError(f"too few internal validation layouts for {blocks} blocks")
        for offset in rng.choice(len(pool), size=per_scale, replace=False):
            yield pool[int(offset)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-data", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--sample-seed", type=int, default=20261125)
    args = parser.parse_args(argv)

    if args.output.exists() or args.per_scale < 1 or args.sample_seed < 0:
        parser.error("choose a new output, positive per-scale count and nonnegative sample seed")
    labels = [path.stem for path in args.checkpoints]
    if len(set(labels + ["groupflow"])) != len(labels) + 1:
        parser.error("checkpoint names must be distinct from each other and 'groupflow'")

    cases = GroupFlowCases(args.internal_data, "validation")
    from iccad2026_evaluate import compute_total_score, evaluate_solution

    refiners = {}
    for label, path in zip(labels, args.checkpoints):
        refiners[label] = TopologyRefiner.from_checkpoint(path)
    budget = SearchBudget()
    records = []
    for shard_id, index in selected_cases(cases.data, args.per_scale, args.sample_seed):
        inputs, reference = cases.solve_inputs(shard_id, index)
        n, areas, b2b, p2b, pins, flags, _ = inputs
        started = time.perf_counter()
        initial = cases.initial(inputs)
        initial_seconds = time.perf_counter() - started
        outputs = {"groupflow": (initial.layout, initial_seconds, {})}
        for label, refiner in refiners.items():
            started = time.perf_counter()
            problem = ProblemInput.from_solve(*inputs)
            result = refiner.refine(problem, initial, budget)
            positions = result.layout.tolist()
            elapsed = time.perf_counter() - started
            search = {key: getattr(result, key) for key in
                      ("initial_cost", "best_cost", "steps", "episodes", "lp_calls", "stop_reason")}
            search["layout_changed"] = not np.array_equal(initial.layout, result.layout)
            outputs[label] = (positions, initial_seconds + elapsed, search)

        metrics = cases.data.shards[shard_id][6][index].reshape(-1)
        baseline = dict(area_baseline=float(metrics[0]), hpwl_baseline=float(metrics[-2] + metrics[-1]))
        results = {}
        for label, (positions, seconds, search) in outputs.items():
            score = evaluate_solution(dict(positions=positions, runtime=1.), baseline, flags,
                                      b2b, p2b, pins, areas, reference, median_runtime=1.)
            results[label] = dict(solve_seconds=seconds, metrics=asdict(score), search=search)
        records.append(dict(blocks=n, shard_sha256=cases.data.records[shard_id]["sha256"],
                            layout_index=index, results=results))
        print(json.dumps(dict(case=len(records), blocks=n, layout_index=index, costs={
            label: item["metrics"]["cost"] for label, item in results.items()
        }), allow_nan=False), flush=True)

    aggregate = {}
    for label in ("groupflow", *labels):
        rows = [record["results"][label] for record in records]
        costs = [row["metrics"]["cost"] for row in rows]
        deltas = [cost - record["results"]["groupflow"]["metrics"]["cost"]
                  for cost, record in zip(costs, records)]
        aggregate[label] = dict(
            feasible=sum(row["metrics"]["is_feasible"] for row in rows),
            weighted_cost=compute_total_score(costs, [row["blocks"] for row in records]),
            solve_seconds=sum(row["solve_seconds"] for row in rows),
            layout_changes=sum(row["search"].get("layout_changed", False) for row in rows),
            cost_decreased=sum(delta < -1e-7 for delta in deltas),
            cost_increased=sum(delta > 1e-7 for delta in deltas),
        )
    report = dict(source=cases.source, sample_seed=args.sample_seed, per_scale=args.per_scale,
                  checkpoints={label: sha256(path) for label, path in zip(labels, args.checkpoints)},
                  budget=asdict(budget), runtime_factor=1., aggregate=aggregate, records=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(aggregate, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
