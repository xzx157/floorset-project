"""Compare axis schedules on identical v020 layouts from internal validation."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from project.scripts.experiment_store import checkpoint_paths, save_json, sha256

from ..v020_reference_graph_ppo.runtime import load_reference_model, official_metrics, score_total
from ..v048_operator_q.moves import warmup
from ..v048_operator_q.policy import OperatorPolicy
from ..v048_operator_q.search import OperatorRefiner
from .cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, SCALES, V020Cases
from .policy import AxisPolicy
from .search import AxisConfig, AxisRefiner


def evaluate(case, layout):
    result = official_metrics(case, layout)
    return {
        "cost": float(result.cost), "feasible": bool(result.is_feasible),
        "wire": float(result.hpwl_total), "area": float(result.bbox_area),
        "wire_gap": float(result.hpwl_gap), "area_gap": float(result.area_gap),
        "boundary": int(result.boundary_violations),
        "grouping": int(result.grouping_violations), "mib": int(result.mib_violations),
    }


def compare(cases, methods):
    rows = []
    for case in cases:
        baseline = evaluate(case, case.initial.layout)
        row = {
            "group": case.group, "blocks": case.blocks, "initial_seconds": case.initial_seconds,
            "v020": baseline["cost"], "metrics": {"v020": baseline}, "refinement": {},
        }
        for name, (refiner, config) in methods.items():
            start = time.perf_counter()
            result = refiner.refine(case.problem, case.initial, *config)
            elapsed = time.perf_counter() - start
            metrics = evaluate(case, result.layout)
            row[name] = metrics["cost"]
            row["metrics"][name] = metrics
            row["refinement"][name] = {**result.diagnostics, "seconds": elapsed}
        rows.append(row)
        print(f"{case.blocks:3d} blocks  " + "  ".join(
            f"{name}={row[name]:.7f}" for name in ("v020", *methods)), flush=True)
    return rows


def aggregate(rows, methods):
    baseline = np.array([row["v020"] for row in rows])
    summary = {}
    for name in ("v020", *methods):
        costs = np.array([row[name] for row in rows])
        delta = costs - baseline
        metrics = [row["metrics"][name] for row in rows]
        work = [row["refinement"][name] for row in rows if name in row["refinement"]]
        summary[name] = {
            "weighted": score_total(rows, name), "mean": float(costs.mean()),
            "feasible": sum(item["feasible"] for item in metrics),
            "wins_ties_losses": [int((delta < -1e-8).sum()), int((abs(delta) <= 1e-8).sum()),
                                 int((delta > 1e-8).sum())],
            "soft": {key: sum(item[key] for item in metrics) for key in ("boundary", "grouping", "mib")},
            "refinement_seconds": sum(item["seconds"] for item in work),
            "lp_calls": sum(item["lp_calls"] for item in work),
        }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026112506)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if args.per_scale < 1 or output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a positive sample count and a new output inside project/")

    torch.set_num_threads(2)
    warmup()
    cases = V020Cases(args.data, "validation", args.scales, args.per_scale, args.seed)
    old_path = checkpoint_paths(
        PROJECT / "ml/initial_placement/experiments/versions/v039_v020_operator_q")["operator_q"]
    old_reference = load_reference_model()
    reference = load_reference_model(args.reference)
    deterministic = AxisRefiner(reference)
    config = AxisConfig()
    myopic_path, q_path = args.models / "myopic.npz", args.models / "q.npz"
    methods = {
        "v039": (OperatorRefiner(old_reference, OperatorPolicy.load(old_path)), ()),
        "fixed2": (deterministic, (AxisConfig(calls=2),)),
        "fixed4": (deterministic, (config,)),
        "myopic": (AxisRefiner(reference, AxisPolicy.load(myopic_path)), (config,)),
        "q": (AxisRefiner(reference, AxisPolicy.load(q_path)), (config,)),
    }
    rows = compare(cases, methods)
    summary = aggregate(rows, methods)
    result = {
        "cases": len(rows), "source": cases.source, "scales": args.scales,
        "seed": args.seed, "per_scale": args.per_scale,
        "initialization_seconds": cases.initialization_seconds,
        "initial_seconds": sum(row["initial_seconds"] for row in rows),
        "sha256": {key: sha256(path) for key, path in {
            "old_q": old_path, "reference": args.reference, "myopic": myopic_path, "q": q_path,
        }.items()},
        "axis_config": asdict(config), "summary": summary, "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, result)
    print(json.dumps(summary), flush=True)
    return 0 if all(item["feasible"] == len(rows) for item in summary.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
