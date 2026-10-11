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
import re
import sys
import tempfile
import time
import tokenize
import traceback

from experiment_store import ExperimentStore, RUNTIME_FILES, fingerprint, git_state, sha256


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
                        help="Working optimizer inside the repo; default: iccad2026contest/my_optimizer.py")
    parser.add_argument("--snapshot", action=argparse.BooleanOptionalAction, default=True,
                        help="Keep source/results/log snapshots (default); --no-snapshot keeps terminal output only")
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--version", help="New/reused immutable version name; default: auto_<source hash>")
    versions.add_argument("--from-version", help="Run archived code instead of the working optimizer")
    parser.add_argument("--include", type=Path, action="append",
                        help="Extra code/config file or directory to snapshot; repeatable")
    parser.add_argument("--design", type=Path, help="Design Markdown file for a new version")
    parser.add_argument("--note", default="", help="Description of this test run")
    parser.add_argument("--store-root", type=Path, default=ROOT / "experiments",
                        help="Archive root; default: experiments/ (normally leave unchanged)")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild INDEX.md without running tests")
    parser.add_argument("--data-path", type=Path, default=ROOT,
                        help="Directory containing LiteTensorDataTest/")
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--case-ids", nargs="+", type=int,
                       help="Unique IDs in 0..99; default: 0 49 99")
    cases.add_argument("--all", action="store_true", help="Test all 100 cases")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--output-dir", type=Path,
                        help="New/empty raw-output directory; default run name includes optimizer and cases; requires --snapshot")
    parser.add_argument("--require-feasible", action="store_true",
                        help="Exit 2 if the pipeline passes but any layout is infeasible")
    args = parser.parse_args()
    if not args.snapshot and (args.output_dir or args.rebuild_index):
        parser.error("--no-snapshot cannot be combined with --output-dir or --rebuild-index")
    if args.snapshot:
        return run(args, parser)
    # Work in a private temporary directory: no persistent version, result,
    # archived run or index is created when snapshots are disabled.
    temporary_parent = ROOT / "reports/manual"
    temporary_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".test_optimizer_", dir=temporary_parent) as temporary:
        exit_code = run(args, parser, Path(temporary))
    print(f"Snapshots disabled: temporary source/results/logs removed; exit={exit_code}")
    return exit_code


def run(args, parser, temporary_root=None):
    store_root = (temporary_root / "archive" if temporary_root and not args.from_version
                  else args.store_root)
    store = ExperimentStore(ROOT, store_root)
    if args.rebuild_index:
        print(store.rebuild_index())
        return 0
    if args.from_version and (args.optimizer or args.include or args.design):
        parser.error("--from-version cannot be combined with --optimizer, --include or --design")
    case_ids = list(range(100)) if args.all else (
        args.case_ids if args.case_ids is not None else [0, 49, 99])
    if args.threads < 1 or any(i < 0 or i > 99 for i in case_ids):
        parser.error("Use threads >= 1 and case IDs in 0..99")
    if len(set(case_ids)) != len(case_ids):
        parser.error("Case IDs must be unique")
    original_cwd = Path.cwd()
    working_optimizer = (args.optimizer or ROOT / "iccad2026contest/my_optimizer.py").resolve()
    try:
        version_dir, manifest = store.prepare(
            working_optimizer, version=args.version, from_version=args.from_version,
            includes=args.include, design=args.design, note=args.note)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    optimizer_name = Path(manifest["optimizer_entry"]).stem
    # Keep directory names readable and bounded for larger case selections.
    file_label = re.sub(r"[^\w.-]", "_", optimizer_name)[:48]
    case_label = "all100" if case_ids == list(range(100)) else "-".join(map(str, case_ids))
    if len(case_label) > 48:
        case_label = "-".join(map(str, case_ids[:6])) + f"-etc_{fingerprint(case_ids)[:12]}"
    run_id = (f"{file_label}__cases_{case_label}__"
              + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_seed{args.seed}")
    output_dir = (temporary_root / "results" if temporary_root else
                  args.output_dir or ROOT / "reports/experiments" / manifest["version"] / run_id).resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        parser.error("--output-dir must be new or empty; previous results are preserved")
    output_dir.mkdir(parents=True, exist_ok=True)
    source_root = version_dir / "source"
    optimizer = source_root / manifest["optimizer_entry"]
    data_path = args.data_path.resolve()
    config = {
        "schema_version": 1, "run_id": run_id, "note": args.note,
        "save_snapshot": args.snapshot, "optimizer_filename": optimizer_name + ".py",
        "command": sys.orig_argv, "started_at": datetime.now().astimezone().isoformat(),
        "case_ids": case_ids, "seed": args.seed, "cpu_threads": args.threads,
        "require_feasible": args.require_feasible, "data_path": str(data_path),
        "raw_output": str(output_dir.relative_to(ROOT)) if output_dir.is_relative_to(ROOT) else str(output_dir),
        "git": git_state(ROOT), "source_working_directory": str(source_root),
        "runner_files": {str(p.relative_to(ROOT)): sha256(p) for p in
                         (Path(__file__).resolve(), ROOT / "scripts/experiment_store.py")},
    }
    archived_run = store.start_run(version_dir, manifest, config) if args.snapshot else None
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
        "version": manifest["version"], "run_id": run_id,
        "save_snapshot": args.snapshot, "optimizer_filename": optimizer_name + ".py",
        "bundle_sha256": manifest["bundle_sha256"],
        "archive_dir": str(archived_run) if archived_run else None,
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
            print(f"Optimizer: {optimizer_name}.py; cases: {case_ids}; snapshot={args.snapshot}")
            print(f"Version: {manifest['version']}; archive: {archived_run or 'disabled'}")
            if not args.snapshot:
                print("Temporary output only; all new source/results/logs will be removed at exit")
            # Relative config imports/reads must use the saved source, not a later
            # working copy. Additional project code/config belongs in --include.
            os.chdir(source_root)
            sys.dont_write_bytecode = True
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
            config["data_files"] = {
                p.relative_to(data_path).as_posix(): sha256(p)
                for case_id in case_ids for p in expected[case_id * 2:case_id * 2 + 2]
            }
            report["stages_passed"].append(report["stage"])

            report["stage"] = "dependencies"
            import numpy as np
            import torch

            torch.set_num_threads(args.threads)
            torch.set_num_interop_threads(1)
            report["packages"] = {p: importlib.metadata.version(p) for p in
                                  ("torch", "numpy", "shapely", "matplotlib", "tqdm", "requests")}
            config["environment"] = {
                "python": platform.python_version(), "packages": report["packages"],
                "platform": platform.platform(), "machine": platform.machine(),
                "cpu": platform.processor(), "host": platform.node(),
            }
            config["comparison_key"] = fingerprint({
                "case_ids": case_ids, "seed": args.seed, "cpu_threads": args.threads,
                "data_files": config["data_files"], "environment": config["environment"],
                "runtime_files": {name: manifest["files"][name] for name in RUNTIME_FILES},
                "runner_files": config["runner_files"],
            })
            report["comparison_key"] = config["comparison_key"]
            sys.path[:0] = [str(optimizer.parent), str(source_root / "iccad2026contest"), str(source_root)]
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
            store.verify(version_dir, manifest)
            require(all(sha256(data_path / name) == digest
                        for name, digest in config["data_files"].items()),
                    "Selected validation files changed during the run")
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
            os.chdir(original_cwd)
            report["finished_at"] = datetime.now().astimezone().isoformat()
            report["wall_seconds"] = time.perf_counter() - start
            save_json(output_dir / "summary.json", report)
            if args.snapshot:
                try:
                    store.finish_run(archived_run, config, report, output_dir)
                except Exception as exc:
                    report.update(pipeline_passed=False, exit_code=1, stage="archive",
                                  failure=f"{type(exc).__name__}: {exc}")
                    traceback.print_exc()
                    save_json(output_dir / "summary.json", report)
                    try:
                        save_json(archived_run / "summary.json", report)
                        store.rebuild_index()
                    except Exception:
                        traceback.print_exc()
            label = "Summary" if args.snapshot else "Temporary summary (removed at exit)"
            print(f"{label}: {output_dir / 'summary.json'}; exit={report['exit_code']}")
    return report["exit_code"]


if __name__ == "__main__":
    # The official validator opens Python source with the default encoding.
    # Re-enter UTF-8 mode so modified files containing Chinese comments work too.
    if not sys.flags.utf8_mode:
        import subprocess

        sys.exit(subprocess.call([sys.executable, "-X", "utf8",
                                  str(Path(__file__).resolve()), *sys.argv[1:]]))
    sys.exit(main())
