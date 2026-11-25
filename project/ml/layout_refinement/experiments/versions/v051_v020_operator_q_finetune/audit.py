"""Compare the v048 parent and v051 fine-tuned operator Q on v020 validation."""

import argparse
from dataclasses import asdict
import json
import time
from pathlib import Path

import numpy as np
import torch

from project.scripts.experiment_store import save_json, sha256

from ..v020_reference_graph_ppo.runtime import (
    load_reference_model,
    official_metrics,
    score_total,
)
from ..v048_operator_q.moves import warmup
from ..v048_operator_q.policy import OperatorPolicy
from ..v048_operator_q.search import OPERATORS, OperatorConfig, OperatorRefiner
from ..v049_axis_slack_q.cases import (
    DATA_ROOT,
    PROJECT,
    REFERENCE_MODEL,
    SCALES,
    V020Cases,
)
from .train import DEFAULT_PARENT


def evaluate(case, layout):
    result = official_metrics(case, layout)
    return {
        "cost": float(result.cost),
        "feasible": bool(result.is_feasible),
        "wire": float(result.hpwl_total),
        "area": float(result.bbox_area),
        "wire_gap": float(result.hpwl_gap),
        "area_gap": float(result.area_gap),
        "boundary": int(result.boundary_violations),
        "grouping": int(result.grouping_violations),
        "mib": int(result.mib_violations),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026112509)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    output = args.output.resolve()
    if (args.per_scale < 1
            or output.exists()
            or not output.is_relative_to(PROJECT)
            or not args.parent.is_file()
            or not args.model.is_file()):
        parser.error("choose positive samples, existing models, and a new output inside project/")

    torch.set_num_threads(2)
    warmup()
    cases = V020Cases(args.data, "validation", args.scales, args.per_scale, args.seed)
    reference = load_reference_model(args.reference)
    config = OperatorConfig()
    methods = {
        "parent": OperatorRefiner(reference, OperatorPolicy.load(args.parent)),
        "finetuned": OperatorRefiner(reference, OperatorPolicy.load(args.model)),
    }
    rows = []
    for index, case in enumerate(cases):
        baseline = evaluate(case, case.initial.layout)
        row = {
            "group": case.group,
            "blocks": case.blocks,
            "initial_seconds": case.initial_seconds,
            "v020": baseline["cost"],
            "metrics": {"v020": baseline},
            "refinement": {},
        }
        for name, refiner in methods.items():
            started = time.perf_counter()
            result = refiner.refine(
                case.problem,
                case.initial,
                config,
                seed=args.seed + index,
            )
            elapsed = time.perf_counter() - started
            metrics = evaluate(case, result.layout)
            row[name] = metrics["cost"]
            row["metrics"][name] = metrics
            row["refinement"][name] = {
                **result.diagnostics,
                "seconds": elapsed,
            }
        rows.append(row)
        print(
            f"{case.blocks:3d} blocks  "
            f"v020={row['v020']:.7f}  parent={row['parent']:.7f}  "
            f"finetuned={row['finetuned']:.7f}",
            flush=True,
        )

    baseline = np.array([row["v020"] for row in rows])
    summary = {}
    for name in ("v020", "parent", "finetuned"):
        costs = np.array([row[name] for row in rows])
        delta = costs - baseline
        metrics = [row["metrics"][name] for row in rows]
        work = [row["refinement"][name] for row in rows if name in row["refinement"]]
        summary[name] = {
            "weighted": score_total(rows, name),
            "mean": float(costs.mean()),
            "feasible": sum(item["feasible"] for item in metrics),
            "wins_ties_losses_vs_v020": [
                int((delta < -1e-8).sum()),
                int((abs(delta) <= 1e-8).sum()),
                int((delta > 1e-8).sum()),
            ],
            "soft": {
                key: sum(item[key] for item in metrics)
                for key in ("boundary", "grouping", "mib")
            },
            "refinement_seconds": sum(item["seconds"] for item in work),
            "operator_calls": {
                action: sum(item.get("operator_calls", {}).get(action, 0) for item in work)
                for action in OPERATORS
            },
        }
    parent_delta = np.array([row["finetuned"] - row["parent"] for row in rows])
    report = {
        "cases": len(rows),
        "source": cases.source,
        "scales": args.scales,
        "per_scale": args.per_scale,
        "seed": args.seed,
        "initialization_seconds": cases.initialization_seconds,
        "initial_seconds": sum(row["initial_seconds"] for row in rows),
        "sha256": {
            "reference": sha256(args.reference),
            "parent": sha256(args.parent),
            "finetuned": sha256(args.model),
        },
        "operator_config": asdict(config),
        "summary": summary,
        "finetuned_vs_parent": [
            int((parent_delta < -1e-8).sum()),
            int((abs(parent_delta) <= 1e-8).sum()),
            int((parent_delta > 1e-8).sum()),
        ],
        "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps(summary), flush=True)
    return 0 if all(item["feasible"] == len(rows) for item in summary.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
