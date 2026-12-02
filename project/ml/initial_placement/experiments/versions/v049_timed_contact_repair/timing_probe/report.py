"""Rescore both recorded layouts using one measured common phase per input."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[7]
sys.path[:0] = [str(ROOT), str(ROOT / "iccad2026contest")]

from iccad2026_evaluate import ContestEvaluator, compute_cost, compute_total_score, evaluate_solution
from project.scripts.experiment_store import save_json, sha256
from project.scripts.score_report import ALPHA_SHA256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True, help="test_optimizer export directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / "project"):
        parser.error("choose a new output path within project/")
    torch.set_num_threads(2)
    record = json.loads((args.official / "summary.json").read_text(encoding="utf-8"))
    saved = json.loads((args.official / "solutions.json").read_text(encoding="utf-8"))["solutions"]
    diagnostics = json.loads((args.official / "diagnostics.json").read_text(encoding="utf-8"))
    trace = [json.loads(line) for line in args.trace.read_text(encoding="utf-8").splitlines()]
    ids = list(range(100))
    if (not record["pipeline_passed"] or not record["all_feasible"] or len(trace) != len(ids) or
            [item["test_id"] for item in saved] != ids or [item["test_id"] for item in diagnostics] != ids):
        raise ValueError("expected a completed official 100-case paired probe")

    median_file = ROOT / "project/docs/official/alpha_median_runtimes.csv"
    if sha256(median_file) != ALPHA_SHA256:
        raise ValueError("Alpha per-case median table changed")
    with median_file.open(encoding="utf-8-sig", newline="") as stream:
        medians = {int(r["test_id"]): float(r["median_runtime_s"]) for r in csv.DictReader(stream)}

    evaluator = ContestEvaluator(str(ROOT), verbose=False)
    evaluator._load_dataset()
    rows = []
    for i, probe in enumerate(trace):
        n, common = probe["blocks"], probe["common_seconds"]
        if n != saved[i]["block_count"] or probe["v049"]["positions"] != saved[i]["positions"]:
            raise ValueError(f"trace does not match official saved solution {i}")
        sample = evaluator.dataset[i]
        areas, b2b, p2b, pins, constraints = sample["input"]
        baseline, targets = evaluator._extract_baseline(i, sample["label"], b2b, p2b, pins, n)
        row = {"test_id": i, "blocks": n, "common_seconds": common}
        for name in ("v048", "v049"):
            geometry = probe[name]["geometry_seconds"]
            positions = probe[name]["positions"]
            metrics = diagnostics[i]
            if name == "v048":
                metrics = asdict(evaluate_solution({"positions": positions, "runtime": 1.}, baseline,
                                                    constraints, b2b, p2b, pins, areas, targets, median_runtime=1.))
            if not metrics["is_feasible"] or any(x < 0 or y < 0 for x, y, _, _ in positions):
                raise ValueError(f"illegal {name} endpoint for case {i}")
            ratio = (common + geometry) / max(.01, medians[i])
            cost = compute_cost(metrics["hpwl_gap"], metrics["area_gap"], metrics["violations_relative"], ratio, True)
            row[name] = {
                "cost_r1": metrics["cost"], "cost_alpha": cost, "solve_seconds": common + geometry,
                "geometry_seconds": geometry, "hpwl_gap": metrics["hpwl_gap"], "area_gap": metrics["area_gap"],
                "soft_violations": metrics["total_soft_violations"],
                "time_at_floor": max(.01, ratio) ** .3 <= .7,
            }
        rows.append(row)

    blocks = [r["blocks"] for r in rows]
    totals = {}
    for name in ("v048", "v049"):
        values = [row[name] for row in rows]
        totals[name] = {
            key: compute_total_score([value[key] for value in values], blocks)
            for key in ("cost_r1", "cost_alpha")
        }
        totals[name].update({key: sum(value[key] for value in values)
                             for key in ("solve_seconds", "geometry_seconds", "time_at_floor")})
    saved_report = {
        "time_scope": "Measured shared legalization plus individual geometry pass and output conversion",
        "alpha_medians_sha256": ALPHA_SHA256, "trace_sha256": sha256(args.trace),
        "probe_summary_sha256": sha256(args.official / "summary.json"),
        "hard_feasible_cases_per_version": len(rows), "common_seconds": sum(r["common_seconds"] for r in rows),
        "summary": totals, "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, saved_report)
    print(json.dumps(totals, indent=2), flush=True)


if __name__ == "__main__":
    main()
