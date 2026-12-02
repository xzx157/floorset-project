"""Verify both endpoints of the official paired trace and rescore elapsed time."""

import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[7]
sys.path[:0] = [str(ROOT), str(ROOT / "iccad2026contest")]

from iccad2026_evaluate import ContestEvaluator, compute_cost, compute_total_score, evaluate_solution
from project.scripts.experiment_store import save_json, sha256
from project.scripts.score_report import ALPHA_SHA256


FIELDS = ("boundary_violations", "grouping_violations", "mib_violations")


def _records(official, trace, *, allow_errors=False):
    summary = json.loads((official / "summary.json").read_text(encoding="utf-8"))
    result = json.loads((official / "result.json").read_text(encoding="utf-8"))
    successes = [row for row in result["test_results"] if not row.get("error")]
    failures = {row["test_id"] for row in result["test_results"] if row.get("error")}
    traces = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    if not allow_errors and (failures or not summary["pipeline_passed"] or not summary["all_feasible"]):
        raise ValueError("the official entry must pass for the selected cases")
    if len(traces) != len(successes):
        raise ValueError("paired trace count does not match completed cases")
    matched = {}
    for row, traced in zip(successes, traces):
        case = row["test_id"]
        if (case in matched or row["block_count"] != case + 21 or traced["blocks"] != row["block_count"]
                or traced["v051"]["positions"] != row["positions"] or not row["is_feasible"]):
            raise ValueError(f"invalid paired trace on case {case}")
        matched[case] = row, traced
    return matched, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--retry-trace", type=Path)
    parser.add_argument("--retry-official", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / "project"):
        parser.error("choose a new output path within project/")
    if bool(args.retry_trace) != bool(args.retry_official):
        parser.error("provide both retry inputs")
    torch.set_num_threads(2)

    selected, failed = _records(args.official, args.trace, allow_errors=bool(args.retry_trace))
    if args.retry_trace:
        retry, _ = _records(args.retry_official, args.retry_trace)
        if set(retry) != failed or any(traced["search"]["attempted"] for _, traced in selected.values()):
            raise ValueError("retries must cover all failures and reused cases must skip the repaired branch")
        selected.update(retry)
    if sorted(selected) != list(range(100)):
        raise ValueError("expected official pairs for all 100 cases")

    median_file = ROOT / "project/docs/official/alpha_median_runtimes.csv"
    if sha256(median_file) != ALPHA_SHA256:
        raise ValueError("Alpha per-case median table changed")
    with median_file.open(encoding="utf-8-sig", newline="") as stream:
        medians = {int(r["test_id"]): float(r["median_runtime_s"]) for r in csv.DictReader(stream)}

    evaluator = ContestEvaluator(str(ROOT), verbose=False)
    evaluator._load_dataset()
    rows = []
    for case_id in range(100):
        documented, trace = selected[case_id]
        blocks = trace["blocks"]
        sample = evaluator.dataset[case_id]
        areas, b2b, p2b, pins, constraints = sample["input"]
        baseline, targets = evaluator._extract_baseline(case_id, sample["label"], b2b, p2b, pins, blocks)
        row = {"test_id": case_id, "blocks": blocks, "search": trace["search"]}
        for name in ("v050", "v051"):
            metrics = asdict(evaluate_solution({"positions": trace[name]["positions"], "runtime": 1.},
                                               baseline, constraints, b2b, p2b, pins, areas, targets,
                                               median_runtime=1.))
            if name == "v051" and not math.isclose(metrics["cost"], documented["cost"], rel_tol=1e-9):
                raise ValueError(f"saved official cost differs on case {case_id}")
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
        if any(a > b for a, b in zip(row["v051"]["violations"], row["v050"]["violations"])):
            raise ValueError(f"soft protection failed on case {case_id}")
        rows.append(row)

    totals = {}
    for name in ("v050", "v051"):
        totals[name] = {key: compute_total_score([r[name][key] for r in rows], [r["blocks"] for r in rows])
                        for key in ("cost_r1", "cost_alpha")}
        totals[name]["seconds"] = sum(row[name]["seconds"] for row in rows)
        totals[name]["at_time_floor"] = sum(row[name]["at_time_floor"] for row in rows)
        totals[name]["violations"] = [sum(r[name]["violations"][i] for r in rows) for i in range(len(FIELDS))]
    totals["accepted"] = sum(row["search"]["accepted"] for row in rows)
    totals["cone_seconds"] = sum(row["search"]["seconds"] for row in rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "alpha_medians_sha256": ALPHA_SHA256, "trace_sha256": sha256(args.trace),
        "official_summary_sha256": sha256(args.official / "summary.json"),
        "retried_case_ids": sorted(failed),
        "hard_feasible_cases_per_version": len(rows), "summary": totals, "rows": rows,
    }
    if args.retry_trace:
        report["retry_trace_sha256"] = sha256(args.retry_trace)
        report["retry_official_summary_sha256"] = sha256(args.retry_official / "summary.json")
    save_json(output, report)
    print(json.dumps(totals, indent=2), flush=True)


if __name__ == "__main__":
    main()
