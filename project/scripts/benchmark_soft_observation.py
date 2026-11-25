"""Measure frozen v1/v2 PPO on matched audited internal validation starts.

Each checkpoint uses the same geometry settings, initial layout, time limits and
search seed. The fixed-topology control runs one sizing evaluation. Full layouts
and per-run metrics stay in a new local output directory, never in checkpoints.
"""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import SearchBudget
from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import selected_cases
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from project.ml.layout_refinement.experiments.versions.v008_sizing_first.search import SizingFirstRefiner
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.inference import SoftObservationRefiner
from project.scripts.experiment_store import sha256


ROOT = Path(__file__).resolve().parents[2]
REFINEMENT = ROOT / "project/ml/layout_refinement"
METHODS = ("groupflow", "fixed_once", "old_ppo", "new_ppo")


def compare(records, first, second):
    deltas = [r["results"][first]["cost"] - r["results"][second]["cost"] for r in records]
    return dict(better=sum(d < -1e-7 for d in deltas), equal=sum(abs(d) <= 1e-7 for d in deltas),
                worse=sum(d > 1e-7 for d in deltas),
                mean_cost_delta=float(np.mean(deltas)), min_cost_delta=min(deltas), max_cost_delta=max(deltas))


def aggregate(records, total_score):
    result = {}
    for method in METHODS:
        rows = [r["results"][method] for r in records]
        times = [r["solve_seconds"] for r in rows]
        result[method] = dict(
            cost=total_score([r["cost"] for r in rows], [r["blocks"] for r in records]),
            feasible=sum(r["feasible"] for r in rows), runs=len(rows),
            solve_seconds=sum(times), mean_solve_seconds=float(np.mean(times)),
            p95_solve_seconds=float(np.quantile(times, .95)),
            refinement_seconds=sum(r["refinement_seconds"] for r in rows),
            **{key: sum(r[key] for r in rows) for key in ("lp_calls", "evaluations", "size_trials", "steps")},
            **{key: sum(r["metrics"].get(key, 0) for r in rows) for key in
               ("boundary_violations", "grouping_violations", "mib_violations", "total_soft_violations")},
            topology_improvement_runs=sum(r["topology_improved"] for r in rows),
            stop_reasons=dict(Counter(r["stop_reason"] for r in rows)),
            errors=sum(r["error"] is not None for r in rows),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-data", type=Path, default=ROOT / "project/ml/initial_placement/data/transformer")
    parser.add_argument("--old-checkpoint", type=Path, default=REFINEMENT / "checkpoints/v007_groupflow_annealed_20261123.npz")
    parser.add_argument("--checkpoint", type=Path, default=REFINEMENT / "experiments/versions/v010_soft_observation/checkpoints/soft_observation_smoke_20261123.npz")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--sample-seed", type=int, default=20261125)
    args = parser.parse_args()
    if (args.output_dir.exists() or args.per_scale < 1 or args.sample_seed < 0
            or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds)
            or not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("choose a new directory, positive counts/time and distinct nonnegative seeds")
    if not args.output_dir.resolve().is_relative_to(ROOT / "project"):
        parser.error("output must be inside project/")

    started = time.perf_counter()
    previous = SizingFirstRefiner.from_adapted_checkpoint(args.old_checkpoint)
    old_init = time.perf_counter() - started
    started = time.perf_counter()
    current = SoftObservationRefiner.from_checkpoint(args.checkpoint)
    new_init = time.perf_counter() - started
    if previous.config != current.config or previous.annealing != current.annealing:
        raise ValueError("paired comparison requires identical search and geometry settings")
    cases = LazyGroupFlowCases(args.internal_data, "validation")
    from iccad2026_evaluate import ALPHA, BETA, compute_total_score, evaluate_solution

    checkpoints = {"old_ppo": args.old_checkpoint, "new_ppo": args.checkpoint}
    hashes = {name: sha256(path) for name, path in checkpoints.items()}
    budget = replace(SearchBudget(), max_seconds=args.seconds)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    settings = dict(
        schema="soft_observation_quality/v1", source=cases.source,
        checkpoint_sha256=hashes, initialization_seconds=dict(old_ppo=old_init, new_ppo=new_init),
        config=asdict(previous.config), annealing=asdict(previous.annealing), budget=asdict(budget),
        seeds=args.seeds, per_scale=args.per_scale, sample_seed=args.sample_seed, runtime_factor=1.,
        fixed_control="one initial-topology sizing pass, at most 16 LP calls; may finish early",
        new_training=dict(updates=len(current.policy.metadata["history"]),
                          steps=sum(h["transitions"] for h in current.policy.metadata["history"]),
                          checkpoint_stage="integration_smoke"),
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in (
            Path(__file__).resolve(), REFINEMENT / "experiments/versions/v008_sizing_first/search.py",
            REFINEMENT / "experiments/versions/v010_soft_observation/inference.py",
            REFINEMENT / "experiments/versions/v010_soft_observation/environment.py",
            REFINEMENT / "experiments/versions/v010_soft_observation/policy.py")},
    )
    (args.output_dir / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    records = []
    for case, (shard_id, index) in enumerate(selected_cases(cases.data, args.per_scale, args.sample_seed), 1):
        inputs, reference = cases.solve_inputs(shard_id, index)
        n, areas, b2b, p2b, pins, flags, _ = inputs
        began = time.perf_counter()
        initial = cases.initial(inputs)
        stage_one = time.perf_counter() - began
        began = time.perf_counter()
        problem = ProblemInput.from_solve(*inputs)
        handoff = time.perf_counter() - began
        initial_layout = np.asarray(initial.layout)
        if not check_layout(problem, initial_layout).is_feasible:
            raise ValueError(f"illegal GroupFlow start for internal case {case}")
        metrics = cases.data.shards[shard_id][6][index].reshape(-1)
        baseline = dict(area_baseline=float(metrics[0]), hpwl_baseline=float(metrics[-2] + metrics[-1]))
        for seed in args.seeds:
            limits = replace(budget, seed=seed)
            plans = {"fixed_once": (previous, replace(limits, max_steps=0)),
                     "old_ppo": (previous, limits), "new_ppo": (current, limits)}
            order = list(plans)
            offset = (len(records) % len(order))
            order = order[offset:] + order[:offset]
            outputs = {"groupflow": (initial_layout.copy(), None, 0., None)}
            for label in order:
                refiner, cap = plans[label]
                began = time.perf_counter()
                try:
                    result = refiner.refine(problem, initial, cap)
                    outputs[label] = (result.layout, result, time.perf_counter() - began, None)
                except Exception as exc:
                    outputs[label] = (None, None, time.perf_counter() - began, repr(exc))

            results, layouts = {}, {}
            # Official reference data enters only this post-solve scoring block.
            for label in METHODS:
                layout, result, elapsed, error = outputs[label]
                measured = {}
                if layout is not None:
                    score = evaluate_solution(dict(positions=layout.tolist(), runtime=1.), baseline,
                                              flags, b2b, p2b, pins, areas, reference, median_runtime=1.)
                    measured = asdict(score)
                    feasible = score.is_feasible and check_layout(problem, layout).is_feasible
                    cost = score.cost if feasible else 10.
                    layouts[label] = layout.tolist()
                    measured["uncapped_cost"] = ((1 + ALPHA * (max(0, score.hpwl_gap) + max(0, score.area_gap)))
                                                  * math.exp(BETA * score.violations_relative))
                else:
                    feasible, cost = False, 10.
                    layouts[label] = None
                stats = {key: getattr(result, key) if result is not None else 0 for key in
                         ("evaluations", "lp_calls", "size_trials", "steps")}
                topology_improved = (result is not None and result.best_cost <
                                     result.diagnostics.get("initial_sized_cost", result.best_cost) - 1e-12)
                results[label] = dict(cost=cost, feasible=bool(feasible), metrics=measured,
                                      solve_seconds=stage_one + (handoff + elapsed if label != "groupflow" else 0.),
                                      refinement_seconds=elapsed, **stats,
                                      proxy=result.best_cost if result is not None else None,
                                      topology_improved=bool(topology_improved),
                                      stop_reason=result.stop_reason if result is not None else ("initial" if not error else "error"),
                                      sizing_passes=result.diagnostics.get("sizing_passes", []) if result is not None else [],
                                      error=error)
            same_layout = (outputs["old_ppo"][0] is not None and outputs["new_ppo"][0] is not None
                           and np.allclose(outputs["old_ppo"][0], outputs["new_ppo"][0], atol=1e-8, rtol=0.))
            record = dict(case=case, blocks=n, layout_index=index, seed=seed,
                          shard_sha256=cases.data.records[shard_id]["sha256"],
                          stage_one_seconds=stage_one, handoff_seconds=handoff,
                          same_old_new_layout=bool(same_layout), results=results)
            records.append(record)
            with (args.output_dir / "records.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            with (args.output_dir / "layouts.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(case=case, seed=seed, layouts=layouts), allow_nan=False) + "\n")
            print(json.dumps(dict(case=case, blocks=n, index=index, seed=seed,
                                  costs={name: row["cost"] for name, row in results.items()},
                                  same_old_new_layout=bool(same_layout)), allow_nan=False), flush=True)

    for name, path in checkpoints.items():
        if sha256(path) != hashes[name]:
            raise RuntimeError(f"checkpoint changed during evaluation: {name}")
    report = dict(**settings, aggregate=aggregate(records, compute_total_score),
                  by_seed={str(seed): aggregate([r for r in records if r["seed"] == seed], compute_total_score)
                           for seed in args.seeds},
                  by_scale={str(n): aggregate([r for r in records if r["blocks"] == n], compute_total_score)
                            for n in sorted({r["blocks"] for r in records})},
                  new_vs_old=compare(records, "new_ppo", "old_ppo"),
                  new_vs_fixed=compare(records, "new_ppo", "fixed_once"),
                  same_old_new_layouts=sum(r["same_old_new_layout"] for r in records), records=records)
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(dict(output_dir=str(args.output_dir), aggregate=report["aggregate"],
                          new_vs_old=report["new_vs_old"]), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
