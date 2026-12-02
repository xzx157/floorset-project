"""Compare residual cone budgets from exactly the same internal v050 starts."""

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

from ..v048_exact_geometry.sweep import warmup as warmup_sweep
from ..v049_timed_contact_repair.geometry import refine as geometry
from ..v049_timed_contact_repair.repair import warmup as warmup_repair
from ..v050_ecbl_slot_search.audit import soft_counts
from ..v050_ecbl_slot_search.search import refine as room_search
from .geometry import Budget, refine


MODES = {"all_residual": Budget(minimum_boundary=0, minimum_residual=1), "v051": Budget()}


def summarize(rows):
    weights = np.exp((np.asarray([row["blocks"] for row in rows]) - 120.) / 12.)
    base_time = np.asarray([row["v050"]["seconds"] for row in rows])
    base_cost = np.asarray([row["v050"]["cost"] for row in rows])
    totals = {}
    for name in ("v050", *MODES):
        cost = np.asarray([row[name]["cost"] for row in rows])
        elapsed = np.asarray([row[name]["seconds"] for row in rows])
        totals[name] = {
            "weighted_r1": float(np.average(cost, weights=weights)),
            "seconds": float(elapsed.sum()),
            "cost_by_assumed_base_runtime_ratio": {
                str(ratio): float(np.average(cost * np.maximum(.7, np.maximum(
                    .01, ratio * elapsed / base_time) ** .3), weights=weights))
                for ratio in (.2, .3, .5, 1.)
            },
            "soft_violations": np.asarray([row[name]["soft"] for row in rows]).sum(axis=0).tolist(),
            "accepted": sum(row[name]["search"]["accepted"] for row in rows),
            "r1_wins": int((cost < base_cost - 1e-9).sum()),
        }
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-scale", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026120281)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.per_scale < 1 or output.exists() or not output.is_relative_to(ROOT / "project"):
        parser.error("choose a positive sample count and an unused output inside project/")

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cases = LegalizedCases(DATA_ROOT, "validation", SCALES, args.per_scale, args.seed)
    warmup_sweep()
    warmup_repair()
    rows = []
    for index, item in enumerate(cases):
        problem = item.case.problem
        started = time.perf_counter()
        layout, work = geometry(problem, item.layout, item.neural, item.seconds)
        prior = item.seconds + time.perf_counter() - started
        hint = None if work["fallback"] else work["repair"]["soft_after"]
        started = time.perf_counter()
        base, room = room_search(problem, layout, prior, soft_hint=hint)
        base_seconds = prior + time.perf_counter() - started
        results = {}
        for name in tuple(MODES)[::1 if index % 2 == 0 else -1]:
            started = time.perf_counter()
            result, work = refine(problem, base, item.neural, base_seconds,
                                  hint=room.get("soft_after", hint), budget=MODES[name])
            results[name] = result, work, base_seconds + time.perf_counter() - started
        previous = official_metrics(item.case, base)
        before = soft_counts(previous)
        if not previous.is_feasible:
            raise RuntimeError(f"unusable v050 start on {item.case.group}")
        row = {"group": item.case.group, "blocks": problem.block_count, "legalizer_sha256": item.layout_sha256,
               "v050": {"cost": previous.cost, "soft": before, "seconds": base_seconds, "search": room}}
        for name, (layout, search, seconds) in results.items():
            score = official_metrics(item.case, layout)
            after = soft_counts(score)
            if not score.is_feasible or any(a > b for a, b in zip(after, before)):
                raise RuntimeError(f"protection regression on {item.case.group}")
            if score.cost > previous.cost + 1e-9:
                raise RuntimeError(f"quality regression on {item.case.group}")
            row[name] = {"cost": score.cost, "soft": after, "seconds": seconds, "search": search}
        rows.append(row)
        final = row["v051"]
        print(f"{len(rows):2d}/{len(cases.selected)} n={problem.block_count:3d} "
              f"{previous.cost:.7f}/{final['cost']:.7f} {final['search'].get('status', 'skip')} "
              f"{1e3 * final['search']['seconds']:.2f} ms accepted={final['search']['accepted']}", flush=True)

    report = {"seed": args.seed, "per_scale": args.per_scale, "scales": SCALES, "source": cases.source,
              "budgets": {name: vars(budget) for name, budget in MODES.items()},
              "rows": rows, "summary": summarize(rows)}
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
