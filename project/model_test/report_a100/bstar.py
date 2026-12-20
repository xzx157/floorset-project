"""Export and verify the three matched public examples for the official baseline."""
import argparse
import csv
import hashlib
import json
from math import exp, isclose
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TEMPLATE = ROOT / "iccad2026contest/optimizer_template.py"
IDS = [0, 49, 99]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(bstar, v160, output):
    """Run after timing, using the saved geometry solely for verification."""
    sys.path[:0] = [str(ROOT), str(TEMPLATE.parent)]
    import torch
    from iccad2026_evaluate import ContestEvaluator, evaluate_solution

    torch.set_num_threads(2)
    evaluator = ContestEvaluator(str(ROOT), verbose=False)
    evaluator._load_dataset()
    records = {}
    for name, folder in (("bstar", bstar), ("v160", v160)):
        report = read(folder / "summary.json")
        assert report["pipeline_passed"] and report["stage"] == "complete"
        assert report["case_ids"] == IDS and report["cpu_threads"] == 2 and report["seed"] == 20261011
        if name == "bstar":
            assert report["optimizer_sha256"] == digest(TEMPLATE)
        layouts = read(folder / "solutions.json")["solutions"]
        saved = read(folder / "rescore.json")["results"]
        cases = []
        for i, case, layout, score in zip(IDS, report["cases"], layouts, saved, strict=True):
            assert i == case["test_id"] == layout["test_id"] == score["test_id"]
            assert case["rescore_consistent"] and case["block_count"] == i + 21
            rects = layout["positions"]
            assert len(rects) == i + 21 and all(min(p[:2]) >= 0 and min(p[2:]) > 0 for p in rects)
            sample = evaluator.dataset[i]
            areas, bb, pb, pins, flags = sample["input"]
            base, targets = evaluator._extract_baseline(i, sample["label"], bb, pb, pins, i + 21)
            m = evaluate_solution(dict(positions=rects, runtime=1.), base, flags,
                                  bb, pb, pins, areas, targets, median_runtime=1.)
            assert m.is_feasible == case["is_feasible"] == score["is_feasible"]
            assert all(isclose(m.cost, v, abs_tol=1e-9) for v in (case["cost"], score["cost"]))
            # Split the official combined count into two potentially overlapping sets.
            moved, resized = set(), set()
            for j, (p, goal) in enumerate(zip(rects, targets, strict=True)):
                if flags[j, 1] and any(abs(p[k] - goal[k]) > 1e-4 for k in (0, 1)):
                    moved.add(j)
                if (flags[j, 0] or flags[j, 1]) and any(abs(p[k] - goal[k]) > 1e-4 for k in (2, 3)):
                    resized.add(j)
            assert len(moved | resized) == m.dimension_violations == case["dimension_violations"]
            cases.append(dict(case, moved_preplaced=len(moved), resized_prescribed=len(resized),
                              hpwl_gap=m.hpwl_gap, area_gap=m.area_gap, soft=m.total_soft_violations,
                              soft_max=m.max_possible_violations))
        records[name] = {k: report[k] for k in ("started_at", "finished_at", "optimizer_sha256",
                         "comparison_key", "seed", "cpu_threads", "packages")}
        records[name]["cases"] = cases
        records[name]["sha256"] = {p: digest(folder / p) for p in
                                   ("summary.json", "solutions.json", "rescore.json")}
    assert records["bstar"]["comparison_key"] == records["v160"]["comparison_key"]
    with output.open("x", encoding="utf-8") as f:
        json.dump(records, f, indent=2, allow_nan=False)
        f.write("\n")


def verify(folder):
    records = read(folder / "bstar.json")
    runs = [records[key] for key in ("bstar", "v160")]
    assert runs[0]["comparison_key"] == runs[1]["comparison_key"]
    # Git checkouts may differ only in line endings. Both measured files used CRLF.
    source = TEMPLATE.read_bytes().replace(b"\r\n", b"\n")
    assert runs[0]["optimizer_sha256"] in {hashlib.sha256(source).hexdigest(),
                                         hashlib.sha256(source.replace(b"\n", b"\r\n")).hexdigest()}
    assert runs[1]["optimizer_sha256"] == "92e7a0120e1828effcd9f05bbce33f00343ff78a4072f2f924c5bc3922b4a37a"
    for run in runs:
        assert run["seed"] == 20261011 and run["cpu_threads"] == 2
        for i, c in zip(IDS, run["cases"], strict=True):
            assert i == c["test_id"] and i + 21 == c["block_count"]
            assert c["rescore_consistent"] and c["runtime_seconds"] > 0
            a, b = c["moved_preplaced"], c["resized_prescribed"]
            assert max(a, b) <= c["dimension_violations"] <= a+b
            assert c["is_feasible"] == (not any(c[k] for k in
                   ("overlap_violations", "area_violations", "dimension_violations")))
            q = 1 + (max(0, c["hpwl_gap"]) + max(0, c["area_gap"])) / 2
            penalty = exp(2*c["soft"]/max(1, c["soft_max"]))
            expected = min(9.999999, q*penalty) if c["is_feasible"] else 10
            assert isclose(c["cost"], expected, abs_tol=1e-9)
    print("case, B* cost, v160 cost, B* seconds, v160 seconds, B* moved, B* size mismatches")
    for a, b in zip(*(r["cases"] for r in runs), strict=True):
        print(a["test_id"], a["cost"], b["cost"], a["runtime_seconds"], b["runtime_seconds"],
              a["moved_preplaced"], a["resized_prescribed"])

    # Only the original 300 v160 full-set solves enter the timing sensitivity check.
    assert digest(folder / "public.csv") == read(folder / "audit.json")["export"]["public.csv"]
    with (ROOT / "project/docs/official/alpha_median_runtimes.csv").open(encoding="utf-8-sig") as f:
        medians = {int(r["test_id"]): float(r["median_runtime_s"]) for r in csv.DictReader(f)}
    with (folder / "public.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["variant"] == "v160"]
    assert len(rows) == 300
    for scale in (25.17/96.4282608, 0.20):
        score, floor = 0., 0
        for r in rows:
            ratio = float(r["solve_seconds"]) / max(0.01, medians[int(r["test_id"])] * scale)
            factor = max(0.7, max(0.01, ratio)**0.3)
            score += float(r["normalized_weight"]) * min(9.999999, float(r["local_cost"]) * factor)
            floor += factor == 0.7
        print("Alpha scale", scale, "v160 estimate", score/3, "time floor", floor, "/300")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", nargs=3, type=Path, metavar=("BSTAR_RUN", "V160_RUN", "OUTPUT_JSON"))
    args = parser.parse_args()
    if args.collect:
        collect(*args.collect)
    else:
        verify(HERE / "evidence")
