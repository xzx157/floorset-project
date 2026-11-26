"""Compare v045 and the bounded exact-HPWL pipeline on audited internal cases."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "iccad2026contest"))

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    official_metrics,
)
from project.ml.layout_refinement.experiments.versions.v055_topology_a_q.cases import (
    DATA_ROOT, SCALES, LegalizedCases,
)
from project.ml.layout_refinement.experiments.versions.v058_measured_geometry_budget.search import full_a
from project.scripts.experiment_store import save_json

from .geometry import refine
from .sweep import warmup


def evaluate(item, method):
    started = time.perf_counter()
    layout, work = method(item.case.problem, item.layout, item.neural)
    elapsed = time.perf_counter() - started
    score = official_metrics(item.case, layout)
    if not score.is_feasible:
        raise ValueError(f"{method.__name__} returned an illegal layout on {item.case.group}")
    return {
        "cost": float(score.cost), "geometry_seconds": elapsed, "solve_seconds": elapsed + item.seconds,
        "hpwl_gap": float(score.hpwl_gap), "area_gap": float(score.area_gap),
        "relative_violations": float(score.violations_relative), "work": work,
    }


def summarize(rows):
    blocks = np.asarray([r["blocks"] for r in rows])
    weights = np.exp((blocks - blocks.max()) / 12.)
    baseline_cost = np.asarray([r["v045"]["cost"] for r in rows])
    baseline_time = np.asarray([r["v045"]["solve_seconds"] for r in rows])
    summary = {}
    for name in ("v045", "exact"):
        result = [r[name] for r in rows]
        cost = np.asarray([x["cost"] for x in result])
        elapsed = np.asarray([x["solve_seconds"] for x in result])
        delta = cost - baseline_cost
        summary[name] = {
            "cost_r1": float(np.average(cost, weights=weights)),
            "wins_ties_losses": [int(count) for count in
                                 ((delta < -1e-9).sum(), (abs(delta) <= 1e-9).sum(), (delta > 1e-9).sum())],
            "geometry_seconds": sum(r["geometry_seconds"] for r in result),
            "solve_seconds": float(elapsed.sum()),
            "cost_at_assumed_baseline_runtime_ratio": {
                str(ratio): float(np.average(cost * np.maximum(.7, (ratio * elapsed / baseline_time) ** .3),
                                             weights=weights))
                for ratio in (.2, .3, .5, 1.)
            },
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026112783)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.per_scale < 1 or output.exists() or not output.is_relative_to(ROOT / "project"):
        parser.error("choose a positive sample count and an unused output inside project/")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cases = LegalizedCases(DATA_ROOT, "validation", SCALES, args.per_scale, args.seed)
    warmup()
    methods = [("v045", full_a), ("exact", refine)]
    rows = []
    for index, item in enumerate(cases):
        row = {"group": item.case.group, "blocks": item.case.blocks, "legalizer_sha256": item.layout_sha256,
               "legalize_seconds": item.seconds}
        for name, method in methods[::1 if index % 2 == 0 else -1]:
            row[name] = evaluate(item, method)
        rows.append(row)
        print(f"{index + 1:2d}/{len(cases.selected)} {item.case.blocks:3d} blocks "
              f"A {row['v045']['cost']:.6f}/{row['v045']['solve_seconds']:.3f}s "
              f"exact {row['exact']['cost']:.6f}/{row['exact']['solve_seconds']:.3f}s "
              f"{row['exact']['work']['exact']['statuses']}", flush=True)
    summary = summarize(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, {"seed": args.seed, "per_scale": args.per_scale, "scales": SCALES,
                       "source": cases.source, "rows": rows, "summary": summary})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
