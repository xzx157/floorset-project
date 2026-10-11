"""One-command validation, evaluation, diagnostics and saved-layout re-scoring.

Works with both the original baseline and modified optimizers. Uses the official
scoring functions without changing them. Cases run sequentially in one process.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
import tokenize
import traceback


ROOT = Path(__file__).resolve().parents[1]


class Tee:
    """Send official progress/error messages to both the terminal and run.log."""

    def __init__(self, terminal, logfile):
        self.terminal, self.logfile = terminal, logfile

    def write(self, message):
        self.terminal.write(message)
        self.logfile.write(message)
        self.flush()
        return len(message)

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()

    def isatty(self):
        return False


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save_json(path, data):
    # Reject non-JSON values/NaN instead of silently converting bad coordinates.
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimizer", type=Path,
                        default=ROOT / "iccad2026contest/my_optimizer.py")
    parser.add_argument("--data-path", type=Path, default=ROOT,
                        help="Directory containing LiteTensorDataTest/")
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--case-ids", nargs="+", type=int,
                       help="Unique IDs in 0..99; default: 0 49 99")
    cases.add_argument("--all", action="store_true", help="Test all 100 cases")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--output-dir", type=Path,
                        help="New or empty directory; default: reports/manual/test_<time>")
    parser.add_argument("--require-feasible", action="store_true",
                        help="Exit 2 if the pipeline passes but any layout is infeasible")
    args = parser.parse_args()
    case_ids = list(range(100)) if args.all else (
        args.case_ids if args.case_ids is not None else [0, 49, 99])
    if args.threads < 1 or any(i < 0 or i > 99 for i in case_ids):
        parser.error("Use threads >= 1 and case IDs in 0..99")
    if len(set(case_ids)) != len(case_ids):
        parser.error("Case IDs must be unique")
    output_dir = (args.output_dir or ROOT / "reports/manual" /
                  datetime.now().strftime("test_%Y%m%d_%H%M%S_%f")).resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        parser.error("--output-dir must be new or empty; previous results are preserved")
    output_dir.mkdir(parents=True, exist_ok=True)
    optimizer, data_path = args.optimizer.resolve(), args.data_path.resolve()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    os.environ["MPLBACKEND"] = "Agg"
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    report = {
        "started_at": datetime.now().astimezone().isoformat(),
        "command": sys.orig_argv,
        "cwd": str(Path.cwd()), "optimizer": str(optimizer),
        "data_path": str(data_path), "output_dir": str(output_dir),
        "python": sys.version, "platform": platform.platform(),
        "case_ids": case_ids, "seed": args.seed, "cpu_threads": args.threads,
        "require_feasible": args.require_feasible,
        "pipeline_passed": False, "all_feasible": None,
        "stages_passed": [], "cases": [], "exit_code": 1, "stage": "startup",
    }
    start = time.perf_counter()
    with (output_dir / "run.log").open("w", encoding="utf-8") as logfile, \
            redirect_stdout(Tee(sys.stdout, logfile)), \
            redirect_stderr(Tee(sys.stderr, logfile)):
        try:
            print(f"Output directory: {output_dir}")
            report["stage"] = "syntax_and_data"
            with tokenize.open(optimizer) as source:
                compile(source.read(), str(optimizer), "exec")
            report["optimizer_sha256"] = hashlib.sha256(optimizer.read_bytes()).hexdigest()
            # Require the exact public file structure before loading the official
            # Dataset, whose constructor would otherwise offer a download.
            expected = [data_path / "LiteTensorDataTest" / f"config_{n}" / name
                        for n in range(21, 121)
                        for name in ("litedata_1.pth", "litelabel_1.pth")]
            require(all(p.is_file() for p in expected),
                    "Missing public validation files; restore LiteTensorDataTest first")
            require(len(list((data_path / "LiteTensorDataTest").glob("config_*/*.pth"))) == 200,
                    "Expected exactly 200 public validation .pth files")
            report["stages_passed"].append(report["stage"])

            report["stage"] = "dependencies"
            import numpy as np
            import torch

            torch.set_num_threads(args.threads)
            torch.set_num_interop_threads(1)
            report["packages"] = {p: importlib.metadata.version(p) for p in
                                  ("torch", "numpy", "shapely", "matplotlib", "tqdm", "requests")}
            sys.path.insert(0, str(ROOT / "iccad2026contest"))
            sys.path.insert(0, str(ROOT))
            from iccad2026_evaluate import (
                ContestEvaluator, evaluate_solution, score_saved_solutions, validate_submission,
            )
            report["stages_passed"].append(report["stage"])

            def seed_all():
                random.seed(args.seed)
                np.random.seed(args.seed)
                torch.manual_seed(args.seed)

            report["stage"] = "official_interface"
            seed_all()
            require(validate_submission(str(optimizer), verbose=True),
                    "Official interface validation failed; see run.log")
            report["stages_passed"].append(report["stage"])

            report["stage"] = "evaluate"
            seed_all()  # The dummy validation call must not consume the real run's seed.
            evaluator = ContestEvaluator(str(data_path), verbose=True)
            result = evaluator.evaluate(str(optimizer), test_ids=case_ids)
            save_json(output_dir / "result.json", asdict(result))
            require([r.test_id for r in result.test_results] == case_ids,
                    "Evaluator returned the wrong cases/order")
            report["stages_passed"].append(report["stage"])

            report["stage"] = "output_format"
            errors = [f"case {r.test_id}: {r.error}" for r in result.test_results
                      if r.error is not None]
            require(not errors, "Evaluator caught errors: " + "; ".join(errors))
            for r in result.test_results:
                actual_n = int((evaluator.dataset[r.test_id]["input"][0] != -1).sum().item())
                require(r.block_count == actual_n and isinstance(r.positions, list)
                        and len(r.positions) == actual_n,
                        f"Case {r.test_id}: expected a list of {actual_n} positions")
                require(all(len(p) == 4 and all(math.isfinite(float(v)) for v in p)
                            and p[2] > 0 and p[3] > 0 for p in r.positions),
                        f"Case {r.test_id}: require finite (x,y,w,h), w>0, h>0")
            save_json(output_dir / "solutions.json", {
                "submission": result.submission_name, "timestamp": result.timestamp,
                "solutions": [{"test_id": r.test_id, "block_count": r.block_count,
                               "positions": r.positions} for r in result.test_results],
            })
            report["stages_passed"].append(report["stage"])

            report["stage"] = "rescore"
            rescored = score_saved_solutions(str(output_dir / "solutions.json"),
                                             str(data_path), str(output_dir / "rescore.json"))
            require([r["test_id"] for r in rescored["results"]] == case_ids,
                    "Saved layouts were not all re-scored")
            for original, saved in zip(result.test_results, rescored["results"]):
                require(saved["is_feasible"] == original.is_feasible
                        and all(math.isclose(saved[key], getattr(original, key),
                                             rel_tol=1e-9, abs_tol=1e-9)
                                for key in ("cost", "hpwl_gap", "area_gap")),
                        f"Case {original.test_id}: saved-layout scores changed")
            require(math.isclose(rescored["total_score"], result.total_score,
                                 rel_tol=1e-9, abs_tol=1e-9), "Total score changed")
            report["stages_passed"].append(report["stage"])

            report["stage"] = "diagnostics"
            diagnostics = []
            for r in result.test_results:
                sample = evaluator.dataset[r.test_id]
                area, b2b, p2b, pins, constraints = sample["input"]
                baseline, targets = evaluator._extract_baseline(
                    r.test_id, sample["label"], b2b, p2b, pins, r.block_count)
                metrics = evaluate_solution(
                    {"positions": r.positions, "runtime": 1.0}, baseline,
                    constraints, b2b, p2b, pins, area, targets, median_runtime=1.0)
                diagnostics.append({"test_id": r.test_id, **asdict(metrics)})
                report["cases"].append({
                    "test_id": r.test_id, "block_count": r.block_count,
                    "is_feasible": r.is_feasible, "cost": r.cost,
                    "runtime_seconds": r.runtime_seconds,
                    "rescore_consistent": True,
                    "overlap_violations": metrics.overlap_violations,
                    "area_violations": metrics.area_violations,
                    "dimension_violations": metrics.dimension_violations,
                })
                print(f"Case {r.test_id}: blocks={r.block_count}, feasible={r.is_feasible}, "
                      f"cost={r.cost:.6f}, runtime={r.runtime_seconds:.2f}s")
            save_json(output_dir / "diagnostics.json", diagnostics)
            report["stages_passed"].append(report["stage"])
            report["pipeline_passed"] = True
            report["all_feasible"] = all(r.is_feasible for r in result.test_results)
            report["total_score"] = result.total_score
            report["exit_code"] = 2 if args.require_feasible and not report["all_feasible"] else 0
            report["stage"] = "complete"
            print(f"PASS: pipeline; feasible={result.summary['num_feasible']}/{len(case_ids)}")
            if report["exit_code"] == 2:
                print("FAIL: --require-feasible requested, but some layouts are infeasible")
        except (Exception, KeyboardInterrupt) as exc:
            report["pipeline_passed"] = False
            report["exit_code"] = 1
            report["failure"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            print(f"FAIL at stage {report['stage']}: {report['failure']}")
        finally:
            report["finished_at"] = datetime.now().astimezone().isoformat()
            report["wall_seconds"] = time.perf_counter() - start
            save_json(output_dir / "summary.json", report)
            print(f"Summary: {output_dir / 'summary.json'}; exit={report['exit_code']}")
    return report["exit_code"]


if __name__ == "__main__":
    # The official validator opens Python source with the default encoding.
    # Re-enter UTF-8 mode so modified files containing Chinese comments work too.
    if not sys.flags.utf8_mode:
        import subprocess

        sys.exit(subprocess.call([sys.executable, "-X", "utf8",
                                  str(Path(__file__).resolve()), *sys.argv[1:]]))
    sys.exit(main())
