"""Pair complete geometry schedules on a shared Transformer legalizer output."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "iccad2026contest"))

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import official_metrics
from project.ml.layout_refinement.experiments.versions.v055_topology_a_q.cases import DATA_ROOT, SCALES, LegalizedCases
from project.scripts.experiment_store import save_json

from ..v048_exact_geometry.geometry import refine as baseline
from ..v048_exact_geometry.sweep import warmup as warmup_sweep
from .geometry import refine
from .repair import warmup


def summarize(rows, names):
    sizes = np.asarray([r["blocks"] for r in rows])
    weights = np.exp((sizes - sizes.max()) / 12.)
    baseline_cost = np.asarray([r["v048"]["cost"] for r in rows])
    baseline_seconds = np.asarray([r["v048"]["solve_seconds"] for r in rows])
    result = {}
    for name in names:
        cost = np.asarray([r[name]["cost"] for r in rows])
        elapsed = np.asarray([r[name]["solve_seconds"] for r in rows])
        delta = cost - baseline_cost
        result[name] = {
            "cost_r1": float(np.average(cost, weights=weights)),
            "solve_seconds": float(elapsed.sum()),
            "geometry_seconds": sum(r[name]["geometry_seconds"] for r in rows),
            "wins_ties_losses": [int(x) for x in ((delta < -1e-9).sum(),
                                                  (abs(delta) <= 1e-9).sum(), (delta > 1e-9).sum())],
            "cost_at_assumed_baseline_runtime_ratio": {
                str(ratio): float(np.average(cost * np.maximum(.7, (ratio * elapsed / baseline_seconds) ** .3),
                                             weights=weights))
                for ratio in (.2, .3, .5, 1.)
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-scale", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026120205)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.per_scale < 1 or output.exists() or not output.is_relative_to(ROOT / "project"):
        parser.error("choose a positive sample count and an unused output inside project/")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cases = LegalizedCases(DATA_ROOT, "validation", SCALES, args.per_scale, args.seed)
    warmup_sweep()
    warmup()
    names = ("v048", "v049")
    rows = []
    for index, item in enumerate(cases):
        p = item.case.problem
        row = {"group": item.case.group, "blocks": p.block_count, "legalizer_sha256": item.layout_sha256,
               "legalize_seconds": item.seconds}
        for name in names[::1 if index % 2 == 0 else -1]:
            started = time.perf_counter()
            if name == "v048":
                layout, work = baseline(p, item.layout, item.neural)
            else:
                layout, work = refine(p, item.layout, item.neural, item.seconds)
            elapsed = time.perf_counter() - started
            result = official_metrics(item.case, layout)
            if not result.is_feasible:
                raise ValueError(f"illegal {name} output on {item.case.group}")
            row[name] = {"cost": float(result.cost), "hpwl_gap": float(result.hpwl_gap),
                         "area_gap": float(result.area_gap), "soft": float(result.violations_relative),
                         "geometry_seconds": elapsed, "solve_seconds": elapsed + item.seconds, "work": work}
        rows.append(row)
        print(f"{len(rows):2d}/{len(cases.selected)} {p.block_count:3d} blocks " + " | ".join(
            f"{name} {row[name]['cost']:.6f}/{row[name]['solve_seconds']:.3f}s" for name in names
        ), flush=True)
    summary = summarize(rows, names)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, {"seed": args.seed, "per_scale": args.per_scale, "scales": SCALES,
                       "source": cases.source, "rows": rows, "summary": summary})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
