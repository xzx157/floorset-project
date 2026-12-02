"""Compare three allocations of one deadline on paired internal layouts."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from project.ml.layout_refinement.geometry import check_layout
from project.scripts.experiment_store import save_json, sha256
from ..v020_reference_graph_ppo.runtime import load_reference_model, official_metrics, score_total
from ..v052_legalize_topology_geometry_ab.pipeline import geometry_a
from ..v055_topology_a_q.audit import outcomes
from ..v055_topology_a_q.cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, SCALES, LegalizedCases
from .search import MODES, TOPOLOGY_BUDGET, WORK_FIELDS, BudgetPlan, refine, screen


METHODS = (*MODES, "legacy_full")


def compare(cases, reference, plan, seed):
    rows = []
    for index, item in enumerate(cases):
        case = item.case
        screened = screen(case.problem, item.layout, reference, plan, seed + index)
        row = {
            "group": case.group, "blocks": case.blocks, "legalizer_sha256": item.layout_sha256,
            "legalize_seconds": item.seconds, "methods": {},
        }
        shift = index % len(METHODS)
        for method in METHODS[shift:] + METHODS[:shift]:
            if method == "legacy_full":
                started = time.perf_counter()
                legacy = geometry_a(case.problem, item.layout, item.neural)
                layout = legacy.layout
                feasible = check_layout(case.problem, layout).is_feasible
                seconds = time.perf_counter() - started
                work = {
                    "refine_seconds": seconds, "geometry_seconds": seconds, "topology_seconds": 0.,
                    "a_calls": 1, "qp_seconds": legacy.diagnostics["polish"]["seconds"],
                    "shape_seconds": legacy.diagnostics["neighborhood"]["seconds"],
                }
            else:
                layout, work = refine(
                    case.problem, item.layout, item.neural, reference, plan, method, seed + index,
                    screened=None if method == "direct" else screened,
                )
                feasible = check_layout(case.problem, layout).is_feasible
            metrics = official_metrics(case, layout)
            row[method] = float(metrics.cost)
            row["methods"][method] = {
                **work, "feasible": bool(feasible and metrics.is_feasible),
                "solve_seconds": item.seconds + work["refine_seconds"],
            }
        rows.append(row)
        print(f"{case.blocks:3d} blocks  " + "  ".join(f"{name}={row[name]:.7f}" for name in METHODS), flush=True)
    return rows


def paired_intervals(rows, seed, draws=20000):
    blocks = np.array([row["blocks"] for row in rows])
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(blocks == size) for size in np.unique(blocks)]
    samples = np.concatenate([rng.choice(indices, size=(draws, len(indices))) for indices in strata], axis=1)
    weights = np.exp((blocks[samples[0]] - blocks.max()) / 12.)
    baseline = np.array([row["direct"] for row in rows])[samples] @ weights
    intervals = {}
    for name in METHODS:
        costs = np.array([row[name] for row in rows])[samples] @ weights
        intervals[name] = np.quantile(100. * (costs / baseline - 1.), [.025, .975]).tolist()
    return intervals


def summarize(rows, seed):
    intervals = paired_intervals(rows, seed)
    summary = {}
    for name in METHODS:
        delta = np.array([row[name] - row["direct"] for row in rows])
        work = [row["methods"][name] for row in rows]
        fields = (*WORK_FIELDS, "refine_seconds", "geometry_seconds", "topology_seconds", "solve_seconds")
        result = {
            "weighted": score_total(rows, name), "feasible": sum(row["feasible"] for row in work),
            "wins_ties_losses_vs_direct": outcomes(delta), "relative_cost_ci95_percent": intervals[name],
            **{field: sum(row[field] for row in work) for field in fields if field in work[0]},
        }
        if name != "legacy_full":
            result.update(
                budget_seconds=sum(row["budget_seconds"] for row in work),
                overrun_cases=sum(row["overrun_seconds"] > 0. for row in work),
                max_overrun_seconds=max(row["overrun_seconds"] for row in work),
                total_overrun_seconds=sum(row["overrun_seconds"] for row in work),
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
    parser.add_argument("--profile", type=Path, required=True)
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
    timing = json.loads(args.profile.read_text(encoding="utf-8"))
    if timing["source"]["split"] != "training" or not all(row["feasible"] for row in timing["rows"]):
        raise ValueError("budget calibration must use legal internal training layouts")
    plan = BudgetPlan(timing["seconds_per_block"], timing["polish_seconds_per_block"])
    cases = LegalizedCases(args.data, "validation", args.scales, args.per_scale, args.seed)
    for key in ("initial", "manifest_sha256", "split_audit_sha256", "stage_one_checkpoint_sha256",
                "legalizer_entry_sha256", "device"):
        if timing["source"][key] != cases.source[key]:
            raise ValueError(f"profiling and validation {key} differ")
    rows = compare(cases, load_reference_model(args.reference), plan, args.seed)
    summary = summarize(rows, args.seed)
    report = {
        "cases": len(rows), "source": cases.source, "seed": args.seed, "scales": args.scales,
        "per_scale": args.per_scale, "initialization_seconds": cases.initialization_seconds,
        "profile_sha256": sha256(args.profile), "reference_sha256": sha256(args.reference),
        "plan": asdict(plan), "raw_work_caps": asdict(TOPOLOGY_BUDGET),
        "summary": summary, "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps(summary), flush=True)
    return 0 if all(row["feasible"] == len(rows) for row in summary.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
