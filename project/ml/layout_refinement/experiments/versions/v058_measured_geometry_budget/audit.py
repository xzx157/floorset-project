"""Pair exact full v020 A with two topology allocations on its measured clock."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from project.scripts.experiment_store import save_json, sha256
from ..v020_reference_graph_ppo.runtime import load_reference_model, official_metrics, score_total
from ..v055_topology_a_q.audit import outcomes
from ..v055_topology_a_q.cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, SCALES, LegalizedCases
from ..v057_shared_geometry_budget.search import TOPOLOGY_BUDGET, BudgetPlan, screen
from .search import RAW_ALLOCATIONS, WORK, full_a, refine_raw


METHODS = ("direct", *RAW_ALLOCATIONS)
TOPOLOGY_FRACTION = .30


def compare(cases, reference, seed):
    rows = []
    for index, item in enumerate(cases):
        case = item.case
        direct_layout, direct = full_a(case.problem, item.layout, item.neural)
        plan = BudgetPlan(direct["refine_seconds"] / case.blocks, direct["qp_seconds"] / case.blocks,
                          TOPOLOGY_FRACTION)
        screened = screen(case.problem, item.layout, reference, plan, seed + index)
        work = {"direct": (direct_layout, direct)}
        modes = tuple(RAW_ALLOCATIONS)
        for name in modes if index % 2 == 0 else modes[::-1]:
            work[name] = refine_raw(case.problem, item.layout, item.neural, reference, plan, name,
                                    seed + index, screened=screened)
        row = {
            "group": case.group, "blocks": case.blocks, "legalizer_sha256": item.layout_sha256,
            "legalize_seconds": item.seconds, "methods": {},
        }
        for name, (layout, timed) in work.items():
            metrics = official_metrics(case, layout)
            row[name] = float(metrics.cost)
            row["methods"][name] = {
                **timed, "feasible": bool(metrics.is_feasible),
                "solve_seconds": item.seconds + timed["refine_seconds"],
            }
        rows.append(row)
        print(f"{case.blocks:3d} blocks  budget={direct['budget_seconds']:.3f}s  "
              + "  ".join(f"{name}={row[name]:.7f}" for name in METHODS), flush=True)
    return rows


def summarize(rows, seed):
    blocks = np.array([row["blocks"] for row in rows])
    rng = np.random.default_rng(seed)
    by_size = [np.flatnonzero(blocks == size) for size in np.unique(blocks)]
    samples = np.concatenate([rng.choice(indices, size=(20000, len(indices))) for indices in by_size], axis=1)
    weights = np.exp((blocks[samples[0]] - blocks.max()) / 12.)
    direct = np.array([row["direct"] for row in rows])
    baseline = direct[samples] @ weights
    summary = {}
    for name in METHODS:
        costs = np.array([row[name] for row in rows])
        work = [row["methods"][name] for row in rows]
        change = 100. * ((costs[samples] @ weights) / baseline - 1.)
        fields = (*WORK, "refine_seconds", "budget_seconds", "geometry_seconds", "topology_seconds",
                  "solve_seconds", "overrun_seconds")
        result = {
            "weighted": score_total(rows, name), "feasible": sum(row["feasible"] for row in work),
            "wins_ties_losses_vs_direct": outcomes(costs - direct),
            "relative_cost_ci95_percent": np.quantile(change, [.025, .975]).tolist(),
            "overrun_cases": sum(row["overrun_seconds"] > 0. for row in work),
            "max_overrun_seconds": max(row["overrun_seconds"] for row in work),
            **{field: sum(row[field] for row in work) for field in fields if field in work[0]},
        }
        if name in RAW_ALLOCATIONS:
            result.update(
                candidate_cases=sum(row["finalists"] > 0 for row in work),
                root_replacements=sum(row["replaced_root"] for row in work),
                encoding_errors=sum(row["encoding_error"] is not None for row in work),
            )
        summary[name] = result
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026112632)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if (args.per_scale < 1 or len(set(args.scales)) != len(args.scales)
            or output.exists() or not output.is_relative_to(PROJECT)):
        parser.error("use unique scales, positive sample counts and a new project output")

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cases = LegalizedCases(args.data, "validation", args.scales, args.per_scale, args.seed)
    rows = compare(cases, load_reference_model(args.reference), args.seed)
    summary = summarize(rows, args.seed)
    report = {
        "cases": len(rows), "source": cases.source, "seed": args.seed, "scales": args.scales,
        "per_scale": args.per_scale, "initialization_seconds": cases.initialization_seconds,
        "reference_sha256": sha256(args.reference), "raw_work_caps": {
            "expansions": TOPOLOGY_BUDGET.expansions,
            "candidates_per_expansion": TOPOLOGY_BUDGET.candidates_per_expansion,
            "trials_per_expansion": TOPOLOGY_BUDGET.trials_per_expansion,
            "topology_fraction": TOPOLOGY_FRACTION,
        },
        "summary": summary, "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps(summary), flush=True)
    return 0 if all(row["feasible"] == len(rows) for row in summary.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
