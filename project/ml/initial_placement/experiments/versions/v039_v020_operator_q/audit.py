"""Measure the frozen refiner on the exact same v020 layout per internal case."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from project.ml.initial_placement.transformer_dataset import LayoutDataset
from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.search import InitialPlacement
from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import selected_cases
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import DATA_ROOT, PROJECT
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    official_metrics, score_total,
)
from project.ml.layout_refinement.experiments.versions.v048_operator_q.cases import Case, solve_inputs
from project.scripts.experiment_store import checkpoint_info, save_json, sha256

from .my_optimizer import MyOptimizer, StageOne


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--per-scale", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026112504)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if args.per_scale < 1 or output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a positive sample count and a new output path inside project/")

    version = Path(__file__).resolve().parent
    torch.set_num_threads(2)
    data = LayoutDataset(args.data, "validation", preload=False)
    solver = MyOptimizer()
    rows = []
    for shard_id, index in selected_cases(data, args.per_scale, args.seed):
        record = data.records[shard_id]
        shard = data.shards[shard_id]
        inputs = solve_inputs(shard, index)
        solver._synchronize()
        start = time.perf_counter()
        layout = StageOne.solve(solver, *inputs)
        solver._synchronize()
        initial_seconds = time.perf_counter() - start
        initial = InitialPlacement(layout, solver.stage_one_source)
        problem = ProblemInput.from_solve(*inputs)
        case = Case(f"{record['sha256'][:16]}:{index}", problem.block_count, problem, initial,
                    initial_seconds, shard[6][index].numpy().copy())
        start = time.perf_counter()
        result = solver.refiner.refine(problem, initial)
        refinement_seconds = time.perf_counter() - start
        baseline = official_metrics(case, layout)
        refined = official_metrics(case, result.layout)
        row = {
            "group": case.group, "blocks": case.blocks,
            "v020": float(baseline.cost), "v039": float(refined.cost),
            "v020_feasible": bool(baseline.is_feasible), "v039_feasible": bool(refined.is_feasible),
            "stage_one_seconds": initial_seconds, "stage_two_seconds": refinement_seconds,
            "positions_changed": not np.array_equal(layout, result.layout),
            "stage_two": result.diagnostics,
        }
        rows.append(row)
        print(f"{case.blocks:3d} blocks  v020={baseline.cost:.6f}  "
              f"v039={refined.cost:.6f}  refinement={refinement_seconds:.3f}s", flush=True)
    delta = np.array([row["v039"] - row["v020"] for row in rows])
    report = {
        "cases": len(rows), "source": "audited_internal_validation",
        "data_manifest_sha256": sha256(args.data / "manifest.json"),
        "split_audit_sha256": data.split_audit_sha256,
        "per_scale": args.per_scale, "seed": args.seed, "device": str(solver.device),
        "initialization_seconds": solver.initialization_seconds,
        **checkpoint_info(version),
        "weighted": {name: score_total(rows, name) for name in ("v020", "v039")},
        "mean": {name: float(np.mean([row[name] for row in rows])) for name in ("v020", "v039")},
        "feasible": {name: sum(row[f"{name}_feasible"] for row in rows) for name in ("v020", "v039")},
        "wins_ties_losses": [int((delta < -1e-8).sum()), int((abs(delta) <= 1e-8).sum()),
                             int((delta > 1e-8).sum())],
        "stage_one_seconds": sum(row["stage_one_seconds"] for row in rows),
        "stage_two_seconds": sum(row["stage_two_seconds"] for row in rows),
        "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(report["weighted"], report["wins_ties_losses"], flush=True)
    return 0 if min(report["feasible"].values()) == len(rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
