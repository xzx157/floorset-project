"""Score saved endpoints from the paired official run with the official scorer."""

import argparse
import json
import math
from pathlib import Path
import sys

import torch

from project.ml.layout_refinement.experiments.versions.v063_public_uncapped_topology.search import PRIMARY, TOP5, WIDE
from project.scripts.experiment_store import save_json, sha256


FOLDER = Path(__file__).resolve().parent
ROOT = FOLDER.parents[5]
sys.path.insert(0, str(ROOT / "iccad2026contest"))
from iccad2026_evaluate import ContestEvaluator, compute_total_score, evaluate_solution


ORACLES = {
    "oracle1024_top5": ("guard1024_top5", TOP5 + 1),
    "oracle1024_top16": (PRIMARY, WIDE + 1),
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(rows):
    blocks = [row["blocks"] for row in rows]
    direct = [row["methods"]["direct"]["cost"] for row in rows]
    reference = compute_total_score(direct, blocks)
    summary = {}
    for name in rows[0]["methods"]:
        results = [row["methods"][name] for row in rows]
        costs = [r["cost"] for r in results]
        score = compute_total_score(costs, blocks)
        gains = [a - b for a, b in zip(costs, direct)]
        wins = sum(gain < -1e-9 for gain in gains)
        losses = sum(gain > 1e-9 for gain in gains)
        summary[name] = {
            "weighted": score, "mean": math.fsum(costs) / len(costs),
            "relative_cost_percent": 100. * (score / reference - 1.),
            "wins_ties_losses": [wins, len(gains) - wins - losses, losses],
            "num_feasible": sum(r["is_feasible"] for r in results),
            **{k: math.fsum(r[k] for r in results) for k in (
                "solve_seconds", "geometry_seconds", "topology_seconds", "selection_seconds",
                "changed", "fast_scores", "topology_trials", "a_calls", "qp_calls",
                "shape_modes", "geometry_fallbacks",
            )},
        }
    return summary


def score_run(run, trace):
    config = load(run / "config.json")
    official = load(run / "summary.json")
    saved = load(run / "solutions.json")["solutions"]
    if not official["pipeline_passed"] or not official["all_feasible"]:
        raise ValueError("the official paired run must complete successfully")
    data = Path(config["data_path"])
    if any(sha256(data / filename) != digest for filename, digest in config["data_files"].items()):
        raise ValueError("validation files differ from the saved run")
    evaluator = ContestEvaluator(str(data), verbose=False)
    evaluator._load_dataset()
    rows = []
    with trace.open(encoding="utf-8") as stream:
        paired = zip(config["case_ids"], saved, official["cases"], stream, strict=True)
        for case_id, solution, verified, line in paired:
            record = json.loads(line)
            layouts = record.pop("layouts")
            methods = record["methods"]
            n = record["blocks"]
            if solution["test_id"] != case_id or verified["test_id"] != case_id or n != verified["block_count"]:
                raise ValueError(f"case ordering or block count differs at {case_id}")
            if layouts[methods[PRIMARY]["endpoint"]] != solution["positions"]:
                raise ValueError(f"primary output differs from the official solve at {case_id}")
            sample = evaluator.dataset[case_id]
            area, b2b, p2b, pins, flags = sample["input"]
            baseline, targets = evaluator._extract_baseline(case_id, sample["label"], b2b, p2b, pins, n)
            values = []
            for layout in layouts:
                if len(layout) != n or any(len(r) != 4 or min(r[:2]) < 0. for r in layout):
                    raise ValueError(f"invalid coordinate output at {case_id}")
                result = evaluate_solution(
                    {"positions": layout, "runtime": 1.}, baseline,
                    flags, b2b, p2b, pins, area, targets, median_runtime=1.,
                )
                if not result.is_feasible or not math.isfinite(result.cost):
                    raise ValueError(f"invalid geometry endpoint at {case_id}")
                values.append({
                    "cost": result.cost, "is_feasible": result.is_feasible,
                    "hpwl_gap": result.hpwl_gap, "area_gap": result.area_gap,
                    "boundary_violations": result.boundary_violations,
                    "grouping_violations": result.grouping_violations, "mib_violations": result.mib_violations,
                })
            if not math.isclose(values[methods[PRIMARY]["endpoint"]]["cost"], verified["cost"],
                                rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"official primary score differs at {case_id}")
            direct = methods["direct"]["endpoint"]
            for name, (source, limit) in ORACLES.items():
                winner = min(record["shortlist"][:limit], key=lambda point: values[point]["cost"])
                methods[name] = {**methods[source], "endpoint": winner, "changed": winner != direct}
            for work in methods.values():
                if work["shape_modes"] != 8 * work["a_calls"]:
                    raise ValueError(f"incomplete geometry work at {case_id}")
                work["solve_seconds"] = record["handoff_seconds"] + sum(
                    work[key] for key in ("geometry_seconds", "topology_seconds", "selection_seconds")
                )
                work.update(values[work["endpoint"]])
            rows.append({"test_id": case_id, **record, "endpoints": values})
            print(f"Scored {len(rows)}/{len(config['case_ids'])}, case {case_id}, {len(values)} A layouts", flush=True)
    result = summarize(rows)
    if not math.isclose(result[PRIMARY]["weighted"], official["total_score"], rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("official aggregate score differs")
    return {
        "case_ids": config["case_ids"], "comparison_key": official["comparison_key"],
        "trace_sha256": sha256(trace), "checkpoint_sha256_by_role": config["checkpoint_sha256_by_role"],
        "official_paired_solve_seconds": math.fsum(row["runtime_seconds"] for row in official["cases"]),
        "initialization_seconds": rows[0]["initialization_seconds"],
        "encoding_errors": sum(row["searches"]["encoding_error"] is not None for row in rows),
        "unique_a_calls": sum(len(row["endpoints"]) for row in rows),
        "summary": result, "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    trace = args.trace.resolve()
    if any(not path.is_relative_to(FOLDER / "runs") for path in (run, trace)):
        parser.error("use this version's existing run and trace files")
    output = run / "portfolio.json"
    if output.exists():
        parser.error("portfolio report already exists")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    artifact = score_run(run, trace)
    save_json(output, artifact)
    print(f"Portfolio report saved to {output}", flush=True)


if __name__ == "__main__":
    main()
