"""Integration smoke test: baseline identity, official validation/evaluation/re-score.

This checks that the pipeline works. A baseline layout may be infeasible;
feasibility is reported separately and is not disguised as an interface error.
No training dataset, GPU, process pool, or modified scoring is used.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-ids", type=int, nargs="+", default=[0, 49, 99])
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports" / "smoke")
    args = parser.parse_args()
    if args.threads < 1 or any(i < 0 or i > 99 for i in args.case_ids):
        parser.error("Use threads >= 1 and case IDs in 0..99")
    if len(set(args.case_ids)) != len(args.case_ids):
        parser.error("Case IDs must be unique")

    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    optimizer = ROOT / "iccad2026contest" / "my_optimizer.py"
    template = optimizer.with_name("optimizer_template.py")
    require(optimizer.read_bytes() == template.read_bytes(),
            "my_optimizer.py is no longer an exact baseline copy")
    # Prevent an accidental large/interactive download in a smoke test.
    dataset_files = sorted((ROOT / "LiteTensorDataTest").glob("config_*/*.pth"))
    require(len(dataset_files) == 200,
            "Expected the 200 upstream validation .pth files; restore them first")

    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    commands = []

    def run_official(label: str, forwarded: list[str], cwd: Path) -> None:
        cwd.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(ROOT / "scripts/run_baseline.py"),
                   "--threads", str(args.threads), "--seed", str(args.seed),
                   "--", *forwarded]
        start = time.perf_counter()
        completed = subprocess.run(command, cwd=cwd, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace")
        elapsed = time.perf_counter() - start
        log = cwd / f"{label}.log"
        log.write_text(completed.stdout, encoding="utf-8")
        commands.append({"label": label, "argv": command, "cwd": str(cwd),
                         "returncode": completed.returncode,
                         "wall_seconds": elapsed, "log": str(log)})
        print(f"{label}: exit={completed.returncode}, wall={elapsed:.2f}s", flush=True)
        require(completed.returncode == 0,
                f"{label} failed; inspect {log}\n{completed.stdout[-3000:]}")

    report = {
        "started_at": datetime.now().astimezone().isoformat(),
        "upstream_commit": UPSTREAM_COMMIT,
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cpu_name": platform.processor(),
        "seed": args.seed, "cpu_threads": args.threads,
        "packages": {p: importlib.metadata.version(p) for p in
                     ("torch", "numpy", "shapely", "matplotlib", "tqdm", "requests")},
        "baseline_sha256": sha256(optimizer),
        "template_sha256": sha256(template),
        "dataset_file_count": len(dataset_files),
        "dataset_bytes": sum(p.stat().st_size for p in dataset_files),
        "pipeline_passed": False,
        "cases": [], "commands": commands,
    }
    try:
        run_official("validate", ["--validate", str(optimizer)], report_dir)
        for case_id in args.case_ids:
            case_dir = report_dir / f"case_{case_id:03d}"
            result_path = case_dir / "result.json"
            run_official(f"evaluate_{case_id:03d}",
                         ["--evaluate", str(optimizer), "--data-path", str(ROOT),
                          "--test-id", str(case_id), "--save-solutions",
                          "--output", str(result_path)], case_dir)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            require(result["summary"]["num_tests"] == 1, "Expected exactly one case")
            case = result["test_results"][0]
            require(case.get("error") is None, f"Evaluator caught an error: {case}")
            require(case["test_id"] == case_id, "Wrong case evaluated")
            positions = case["positions"]
            require(len(positions) == case["block_count"], "Incorrect layout length")
            require(all(len(row) == 4 and all(math.isfinite(float(v)) for v in row)
                        and row[2] > 0 and row[3] > 0 for row in positions),
                    "Invalid output coordinates or dimensions")
            solutions_path = case_dir / "my_optimizer_solutions.json"
            require(solutions_path.is_file(), "Solutions JSON was not saved")
            rescore_path = case_dir / "rescore.json"
            run_official(f"rescore_{case_id:03d}",
                         ["--score", str(solutions_path), "--data-path", str(ROOT),
                          "--output", str(rescore_path)],
                         case_dir)
            rescored = json.loads(rescore_path.read_text(encoding="utf-8"))
            require(len(rescored["results"]) == 1, "Expected one re-scored solution")
            rescored_case = rescored["results"][0]
            require(rescored_case["is_feasible"] == case["is_feasible"],
                    "Feasibility changed when re-scoring the saved layout")
            require(math.isclose(rescored_case["cost"], case["cost"],
                                 rel_tol=1e-9, abs_tol=1e-9),
                    "Cost changed when re-scoring the saved layout")
            report["cases"].append({
                "test_id": case_id, "block_count": case["block_count"],
                "is_feasible": case["is_feasible"], "cost": case["cost"],
                "runtime_seconds": case["runtime_seconds"],
                "hpwl_gap": case["hpwl_gap"], "area_gap": case["area_gap"],
                "violations_relative": case["violations_relative"],
                "overlaps": rescored_case["overlaps"],
                "area_violations": rescored_case["area_violations"],
                "rescore_consistent": True,
                "result": str(result_path), "solutions": str(solutions_path),
                "rescore": str(rescore_path),
            })
            print(f"  blocks={case['block_count']}, feasible={case['is_feasible']}, "
                  f"cost={case['cost']:.6f}", flush=True)
        report["pipeline_passed"] = True
    except Exception as exc:
        report["failure"] = str(exc)
        raise
    finally:
        report["finished_at"] = datetime.now().astimezone().isoformat()
        (report_dir / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"PASS: pipeline smoke test. Summary: {report_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
