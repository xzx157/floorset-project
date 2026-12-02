"""Replay internal validation with one common v049 start and the original codec."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "iccad2026contest"))

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import (
    Decoder, ECBL, Incompatible,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import official_metrics
from project.ml.layout_refinement.experiments.versions.v055_topology_a_q.cases import DATA_ROOT, SCALES, LegalizedCases
from project.scripts.experiment_store import save_json

from ..v048_exact_geometry.sweep import warmup as warmup_sweep
from ..v049_timed_contact_repair.geometry import refine as geometry
from ..v049_timed_contact_repair.repair import warmup
from .search import SearchBudget, refine
from .slots import ReferenceSlots


MODES = {"room_only": SearchBudget(repartition=False), "v050": SearchBudget()}


def soft_counts(metrics):
    return metrics.boundary_violations, metrics.grouping_violations, metrics.mib_violations


def compare_codecs(problem, layout):
    try:
        topology = ECBL.from_layout(layout)
    except Incompatible as error:
        original = {"stage": "encode", "reason": str(error)}
    else:
        try:
            Decoder(topology, problem).decode(layout[:, 2:], layout[:, :2])
        except Incompatible as error:
            original = {"stage": "decode", "reason": str(error)}
        else:
            original = {"stage": "ok"}
    try:
        slots = ReferenceSlots.from_layout(layout)
    except Incompatible as error:
        embedded = {"stage": "embed", "reason": str(error)}
    else:
        embedded = {"stage": "ok", "rooms": len(slots.lower)}
    return original, embedded


def summarize(rows):
    weights = np.exp((np.asarray([r["blocks"] for r in rows]) - 120.) / 12.)
    totals = {}
    base_time = np.asarray([r["v049"]["seconds"] for r in rows])
    for key in ("v049", *MODES):
        cost = np.asarray([r[key]["cost"] for r in rows])
        elapsed = np.asarray([r[key]["seconds"] for r in rows])
        totals[key] = {
            "weighted_r1": float(np.average(cost, weights=weights)),
            "seconds": float(elapsed.sum()),
            "cost_by_assumed_base_runtime_ratio": {
                str(ratio): float(np.average(cost * np.maximum(.7, np.maximum(
                    .01, ratio * elapsed / base_time) ** .3), weights=weights))
                for ratio in (.2, .3, .5, 1.)
            },
            "soft_violations": np.asarray([r[key]["soft"] for r in rows]).sum(axis=0).tolist(),
        }
    lost = sum(row["old_codec"]["stage"] != "ok" for row in rows)
    fixed = sum(row["old_codec"]["stage"] != "ok" and row["reference_codec"]["stage"] == "ok" for row in rows)
    return {
        **totals,
        "old_codec_failures": lost,
        "old_codec_failures_resolved": fixed,
        "reference_codec_failures": sum(row["reference_codec"]["stage"] != "ok" for row in rows),
        "attempts": sum(row["v050"]["search"]["trials"] for row in rows),
        "accepted": sum(row["v050"]["search"]["accepted"] for row in rows),
        "same_layouts": sum(row["same_layout"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-scale", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026120209)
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
    rows = []
    for index, item in enumerate(cases):
        p = item.case.problem
        started = time.perf_counter()
        baseline, work = geometry(p, item.layout, item.neural, item.seconds)
        base_seconds = item.seconds + time.perf_counter() - started
        hint = None if work["fallback"] else work["repair"]["soft_after"]
        results = {}
        for name in tuple(MODES)[::1 if index % 2 == 0 else -1]:
            started = time.perf_counter()
            positions, work = refine(p, baseline, base_seconds, soft_hint=hint, budget=MODES[name])
            results[name] = positions, work, base_seconds + time.perf_counter() - started
        old = official_metrics(item.case, baseline)
        old_soft = soft_counts(old)
        old_codec, new_codec = compare_codecs(p, baseline)
        row = {
            "group": item.case.group, "blocks": p.block_count, "legalizer_sha256": item.layout_sha256,
            "v049": {"cost": old.cost, "soft": old_soft, "seconds": base_seconds},
            "old_codec": old_codec, "reference_codec": new_codec,
        }
        for name, (result, search, seconds) in results.items():
            new = official_metrics(item.case, result)
            new_soft = soft_counts(new)
            if not old.is_feasible or not new.is_feasible or any(a > b for a, b in zip(new_soft, old_soft)):
                raise ValueError(f"hard or soft protection failed on {item.case.group}")
            if not np.array_equal(baseline[:, 2:], result[:, 2:]):
                raise ValueError(f"room swap changed block dimensions on {item.case.group}")
            if new.cost > old.cost + 1e-9:
                raise ValueError(f"quality bound did not hold on {item.case.group}")
            row[name] = {"cost": new.cost, "soft": new_soft, "seconds": seconds, "search": search}
        row["same_layout"] = np.array_equal(baseline, results["v050"][0])
        rows.append(row)
        search = row["v050"]["search"]
        print(f"{len(rows):2d}/{len(cases.selected)} n={p.block_count:3d} "
              f"{old_codec['stage']}/{new_codec['stage']} {old.cost:.7f}/{row['v050']['cost']:.7f} "
              f"{search['trials']:2d} trials {1e3 * search['seconds']:.2f} ms {search['reason']}", flush=True)
    report = {"seed": args.seed, "per_scale": args.per_scale, "scales": SCALES, "source": cases.source,
              "budgets": {name: vars(budget) for name, budget in MODES.items()},
              "rows": rows, "summary": summarize(rows)}
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
