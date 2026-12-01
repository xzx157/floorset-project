"""Verify both endpoints of the official paired trace and rescore elapsed time."""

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


FIELDS = ("boundary_violations", "grouping_violations", "mib_violations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / "project"):
        parser.error("choose a new output path within project/")
    torch.set_num_threads(2)

    record = json.loads((args.official / "summary.json").read_text(encoding="utf-8"))
    saved = json.loads((args.official / "solutions.json").read_text(encoding="utf-8"))["solutions"]
    diagnostics = json.loads((args.official / "diagnostics.json").read_text(encoding="utf-8"))
    traces = [json.loads(line) for line in args.trace.read_text(encoding="utf-8").splitlines()]
    preflight = len(traces) == 101 and traces[0]["blocks"] == 5
    if preflight:
        traces = traces[1:]
    if (not record["pipeline_passed"] or not record["all_feasible"] or len(traces) != 100
            or [item["test_id"] for item in saved] != list(range(100))
            or [item["test_id"] for item in diagnostics] != list(range(100))):
        raise ValueError("expected a completed official 100-case paired run")

    median_file = ROOT / "project/docs/official/alpha_median_runtimes.csv"
    if sha256(median_file) != ALPHA_SHA256:
        raise ValueError("Alpha per-case median table changed")
    with median_file.open(encoding="utf-8-sig", newline="") as stream:
        medians = {int(r["test_id"]): float(r["median_runtime_s"]) for r in csv.DictReader(stream)}

    evaluator = ContestEvaluator(str(ROOT), verbose=False)
    evaluator._load_dataset()
    rows = []
    for case_id, (trace, documented, final_metrics) in enumerate(zip(traces, saved, diagnostics)):
        blocks = trace["blocks"]
        if blocks != documented["block_count"] or trace["v050"]["positions"] != documented["positions"]:
            raise ValueError(f"trace differs from official output on case {case_id}")
        sample = evaluator.dataset[case_id]
        areas, b2b, p2b, pins, constraints = sample["input"]
        baseline, targets = evaluator._extract_baseline(case_id, sample["label"], b2b, p2b, pins, blocks)
        before = asdict(evaluate_solution({"positions": trace["v049"]["positions"], "runtime": 1.},
                                          baseline, constraints, b2b, p2b, pins, areas, targets,
                                          median_runtime=1.))
        row = {"test_id": case_id, "blocks": blocks, "search": trace["search"]}
        for name, metrics in (("v049", before), ("v050", final_metrics)):
            if not metrics["is_feasible"] or any(x < 0 or y < 0 for x, y, _, _ in trace[name]["positions"]):
                raise ValueError(f"illegal {name} layout on case {case_id}")
            seconds = trace[name]["seconds"]
            ratio = seconds / max(.01, medians[case_id])
            cost = compute_cost(metrics["hpwl_gap"], metrics["area_gap"], metrics["violations_relative"], ratio, True)
            row[name] = {
                "cost_r1": metrics["cost"], "cost_alpha": cost, "seconds": seconds,
                "violations": [metrics[field] for field in FIELDS],
                "at_time_floor": max(.01, ratio) ** .3 <= .7,
            }
        if any(a > b for a, b in zip(row["v050"]["violations"], row["v049"]["violations"])):
            raise ValueError(f"soft protection failed on case {case_id}")
        rows.append(row)

    totals = {}
    for name in ("v049", "v050"):
        totals[name] = {key: compute_total_score([r[name][key] for r in rows], [r["blocks"] for r in rows])
                        for key in ("cost_r1", "cost_alpha")}
        totals[name]["seconds"] = sum(row[name]["seconds"] for row in rows)
        totals[name]["at_time_floor"] = sum(row[name]["at_time_floor"] for row in rows)
        totals[name]["violations"] = [sum(r[name]["violations"][i] for r in rows) for i in range(len(FIELDS))]
    totals["accepted"] = sum(row["search"]["accepted"] for row in rows)
    totals["topology_seconds"] = sum(row["search"]["seconds"] for row in rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, {
        "alpha_medians_sha256": ALPHA_SHA256, "trace_sha256": sha256(args.trace),
        "official_summary_sha256": sha256(args.official / "summary.json"),
        "dummy_interface_calls_excluded": int(preflight),
        "hard_feasible_cases_per_version": len(rows), "summary": totals, "rows": rows,
    })
    print(json.dumps(totals, indent=2), flush=True)


if __name__ == "__main__":
    main()
