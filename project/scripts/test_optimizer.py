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
import shutil
import sys
import tempfile
import time
import tokenize
import traceback

from experiment_store import ExperimentStore, RUNTIME_FILES, fingerprint, git_state, sha256


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT.parent
ML_TRACK = "ml/initial_placement"
TRACKS = ("traditional", ML_TRACK)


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
                        help="Version's my_optimizer.py in project/traditional or project/ml/initial_placement")
    parser.add_argument("--snapshot", action=argparse.BooleanOptionalAction, default=True,
                        help="Keep results/logs in this version's runs/ (default); --no-snapshot keeps terminal output only")
    parser.add_argument("--note", default="", help="Description of this test run")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild both experiment indexes")
    parser.add_argument("--export-dir", type=Path,
                        help="Copy a --no-snapshot run into a new directory inside project/")
    parser.add_argument("--data-path", type=Path, default=ROOT,
                        help="Directory containing LiteTensorDataTest/")
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--case-ids", nargs="+", type=int,
                       help="Unique IDs in 0..99; default: 0 49 99")
    cases.add_argument("--all", action="store_true", help="Test all 100 cases")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--require-feasible", action="store_true",
                        help="Exit 2 if the pipeline passes but any layout is infeasible")
    args = parser.parse_args()
    if args.rebuild_index:
        for track in TRACKS:
            print(ExperimentStore(PROJECT_ROOT / track).rebuild_index())
        return 0
    if args.optimizer is None:
        parser.error("Testing requires --optimizer (see --help for version paths)")
    if args.export_dir:
        args.export_dir = args.export_dir.resolve()
        if args.snapshot or not args.export_dir.is_relative_to(PROJECT_ROOT) or args.export_dir.exists():
            parser.error("--export-dir requires --no-snapshot and a new directory inside project/")
    if args.snapshot:
        return run(args, parser)
    # Only results are temporary; the selected version's source is used in place.
    with tempfile.TemporaryDirectory(prefix=".tmp-evaluate-", dir=PROJECT_ROOT) as temporary:
        exit_code = run(args, parser, Path(temporary))
        if args.export_dir:
            args.export_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(Path(temporary) / "results", args.export_dir)
            print(f"Benchmark output exported to {args.export_dir}")
    print(f"Snapshots disabled: temporary results/logs removed; exit={exit_code}")
    return exit_code


def run(args, parser, temporary_root=None):
    case_ids = list(range(100)) if args.all else (
        args.case_ids if args.case_ids is not None else [0, 49, 99])
    if args.threads < 1 or any(i < 0 or i > 99 for i in case_ids):
        parser.error("Use threads >= 1 and case IDs in 0..99")
    if len(set(case_ids)) != len(case_ids):
        parser.error("Case IDs must be unique")
    original_cwd = Path.cwd()
    working_optimizer = args.optimizer.resolve()
    track = next((name for name in TRACKS
                  if working_optimizer.is_relative_to(PROJECT_ROOT / name)), None)
    if track is None:
        parser.error(f"Optimizer must be inside project/traditional or project/{ML_TRACK}")
    store = ExperimentStore(PROJECT_ROOT / track)
    try:
        version_dir, metadata = store.prepare(working_optimizer)
        if track == ML_TRACK and "checkpoint_sha256" not in metadata:
            raise ValueError("Missing checkpoints/model.pt for the selected ML version")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    optimizer_name = working_optimizer.stem
    # Keep directory names readable and bounded for larger case selections.
    file_label = re.sub(r"[^\w.-]", "_", metadata["version"] + "__" + optimizer_name)
    case_label = "all100" if case_ids == list(range(100)) else "-".join(map(str, case_ids))
    if len(case_label) > 48:
        case_label = "-".join(map(str, case_ids[:6])) + f"-etc_{fingerprint(case_ids)[:12]}"
    run_id = (f"{file_label}__cases_{case_label}__"
              + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_seed{args.seed}")
    output_dir = (temporary_root / "results" if temporary_root else
                  version_dir / "runs" / run_id).resolve()
    optimizer = version_dir / "my_optimizer.py"
    data_path = args.data_path.resolve()
    config = {
        "schema_version": 3, "run_id": run_id, "note": args.note,
        "optimizer_path": optimizer.relative_to(ROOT).as_posix(),
        "save_snapshot": args.snapshot, "optimizer_filename": optimizer_name + ".py",
        "command": sys.orig_argv, "started_at": datetime.now().astimezone().isoformat(),
        "case_ids": case_ids, "seed": args.seed, "cpu_threads": args.threads,
        "require_feasible": args.require_feasible, "data_path": str(data_path),
        "raw_output": str(output_dir.relative_to(ROOT)) if output_dir.is_relative_to(ROOT) else str(output_dir),
        "git": git_state(ROOT), "runtime_working_directory": str(ROOT),
        "optimizer_sha256": metadata["optimizer_sha256"],
        "runner_files": {str(p.relative_to(ROOT)): sha256(p) for p in
                         (Path(__file__).resolve(), PROJECT_ROOT / "scripts/experiment_store.py")},
    }
    if "checkpoint_sha256" in metadata:
        config["checkpoint_sha256"] = metadata["checkpoint_sha256"]
    if "checkpoint_sha256_by_role" in metadata:
        config["checkpoint_sha256_by_role"] = metadata["checkpoint_sha256_by_role"]
    archived_run = store.start_run(version_dir, metadata, config) if args.snapshot else None
    output_dir.mkdir(parents=True, exist_ok=True)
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
        "version": metadata["version"], "run_id": run_id,
        "save_snapshot": args.snapshot, "optimizer_filename": optimizer_name + ".py",
        "archive_dir": str(archived_run) if archived_run else None,
        "data_path": str(data_path), "output_dir": str(output_dir),
        "python": sys.version, "platform": platform.platform(),
        "case_ids": case_ids, "seed": args.seed, "cpu_threads": args.threads,
        "require_feasible": args.require_feasible,
        "pipeline_passed": False, "all_feasible": None,
        "stages_passed": [], "cases": [], "exit_code": 1, "stage": "startup",
    }
    if "checkpoint_sha256" in metadata:
        report["checkpoint_sha256"] = metadata["checkpoint_sha256"]
    if "checkpoint_sha256_by_role" in metadata:
        report["checkpoint_sha256_by_role"] = metadata["checkpoint_sha256_by_role"]
    start = time.perf_counter()
    with (output_dir / "run.log").open("w", encoding="utf-8") as logfile, \
            redirect_stdout(Tee(sys.stdout, logfile)), \
            redirect_stderr(Tee(sys.stderr, logfile)):
        try:
            print(f"Output directory: {output_dir}")
            print(f"Optimizer: {optimizer_name}.py; cases: {case_ids}; snapshot={args.snapshot}")
            print(f"Version: {metadata['version']}; archive: {archived_run or 'disabled'}")
            if not args.snapshot:
                print("Temporary results/logs only; the version's source is loaded in place")
            # Only the optimizer is versioned. All official runtime code is shared.
            os.chdir(ROOT)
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
            config["runtime_files"] = {name: sha256(ROOT / name) for name in RUNTIME_FILES}
            config["comparison_key"] = fingerprint({
                "case_ids": case_ids, "seed": args.seed, "cpu_threads": args.threads,
                "data_files": config["data_files"], "environment": config["environment"],
                "runtime_files": config["runtime_files"],
                "runner_files": config["runner_files"],
            })
            report["comparison_key"] = config["comparison_key"]
            sys.path[:0] = [str(optimizer.parent), str(ROOT / "iccad2026contest"), str(ROOT)]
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
            store.verify(version_dir, metadata)
            require(all(sha256(ROOT / name) == digest for name, digest in config["runtime_files"].items()),
                    "Shared official runtime files changed during the run")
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
                    store.finish_run(archived_run, config, report)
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
