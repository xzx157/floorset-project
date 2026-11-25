"""Compare equal time budgets with and without sizing-first scheduling."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time

from project.ml.layout_refinement.geometry import ProblemInput
from project.scripts.experiment_store import sha256
from ..v003_topology_ppo.search import SearchBudget
from ..v005_groupflow_training.validate import selected_cases
from ..v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from ..v007_annealed_reward_ppo.checkpoint import load_refiner
from .search import SizingFirstRefiner


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--blocks", type=int, choices=(21, 40, 60, 80, 101, 120))
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--sample-seed", type=int, default=20261125)
    args = parser.parse_args(argv)
    if args.output.exists() or args.per_scale < 1 or args.sample_seed < 0:
        parser.error("choose a new output, positive per-scale count and nonnegative seed")
    if args.seconds <= 0 or not math.isfinite(args.seconds):
        parser.error("seconds must be positive and finite")

    previous = load_refiner(args.checkpoint)
    sizing_first = SizingFirstRefiner(previous.policy, previous.config, annealing=previous.annealing)
    budget = replace(SearchBudget(), max_seconds=args.seconds)
    modes = {
        "fixed_topology": (sizing_first, replace(budget, max_steps=0)),
        "even_split": (previous, budget),
        "sizing_first": (sizing_first, budget),
    }
    cases = LazyGroupFlowCases(args.internal_data, "validation")
    from iccad2026_evaluate import compute_total_score, evaluate_solution

    records = []
    for shard_id, index in selected_cases(cases.data, args.per_scale, args.sample_seed):
        if args.blocks is not None and cases.data.records[shard_id]["blocks"] != args.blocks:
            continue
        inputs, reference = cases.solve_inputs(shard_id, index)
        n, areas, b2b, p2b, pins, flags, _ = inputs
        started = time.perf_counter()
        initial = cases.initial(inputs)
        handed_off = time.perf_counter()
        problem = ProblemInput.from_solve(*inputs)
        stage_one = handed_off - started
        handoff = time.perf_counter() - handed_off
        outputs = {}
        for label, (refiner, limits) in modes.items():
            began = time.perf_counter()
            result = refiner.refine(problem, initial, limits)
            positions = result.layout.tolist()
            outputs[label] = (result, positions, handoff + time.perf_counter() - began)

        metrics = cases.data.shards[shard_id][6][index].reshape(-1)
        baseline = dict(area_baseline=float(metrics[0]), hpwl_baseline=float(metrics[-2] + metrics[-1]))
        results = {}
        for label, (result, positions, elapsed) in outputs.items():
            score = evaluate_solution(dict(positions=positions, runtime=1.), baseline, flags, b2b, p2b,
                                      pins, areas, reference, median_runtime=1.)
            results[label] = dict(cost=score.cost, feasible=score.is_feasible, solve_seconds=stage_one + elapsed,
                                  refinement_seconds=elapsed, proxy=result.best_cost,
                                  evaluations=result.evaluations, lp_calls=result.lp_calls,
                                  size_trials=result.size_trials, steps=result.steps, rounds=result.episodes,
                                  stop_reason=result.stop_reason,
                                  sizing_passes=result.diagnostics.get("sizing_passes", []))
        records.append(dict(blocks=n, layout_index=index, shard_sha256=cases.data.records[shard_id]["sha256"],
                            stage_one_seconds=stage_one, results=results))
        print(json.dumps(dict(case=len(records), blocks=n, results={
            label: {key: stats[key] for key in ("cost", "evaluations", "size_trials", "lp_calls", "stop_reason")}
            for label, stats in results.items()
        }), allow_nan=False), flush=True)

    blocks = [r["blocks"] for r in records]
    aggregate = {}
    for label in modes:
        rows = [r["results"][label] for r in records]
        aggregate[label] = dict(
            cost=compute_total_score([r["cost"] for r in rows], blocks),
            feasible=sum(r["feasible"] for r in rows),
            **{key: sum(r[key] for r in rows) for key in
               ("solve_seconds", "refinement_seconds", "evaluations", "lp_calls", "size_trials", "steps")},
            stop_reasons=dict(Counter(r["stop_reason"] for r in rows)),
        )
    report = dict(source=cases.source, checkpoint_sha256=sha256(args.checkpoint), config=asdict(previous.config),
                  annealing=asdict(previous.annealing), budget=asdict(budget), runtime_factor=1.,
                  sample_seed=args.sample_seed, per_scale=args.per_scale, blocks=args.blocks,
                  aggregate=aggregate, records=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(aggregate, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
