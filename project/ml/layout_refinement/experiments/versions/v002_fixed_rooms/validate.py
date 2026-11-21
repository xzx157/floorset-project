"""Synthetic fixed-room validation, including legacy regressions and fingerprints."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import unittest

import numpy as np

from ..v001_lp_geometry.contracts import ProblemInput
from ..v001_lp_geometry.objective import InputObjective
from .checks import check_layout
from .geometry import GeometryConfig, optimize_geometry
from .rooms import FixedRooms


def synthetic_problem(n, seed):
    rng = np.random.default_rng(seed)
    columns = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / columns))
    cells = np.arange(rows * columns)
    rooms = np.c_[4. + 3 * (cells % columns), 8. + 3 * (cells // columns),
                  np.full(len(cells), 3.), np.full(len(cells), 3.)]
    layout = np.c_[rooms[:n, :2] + .5, np.ones((n, 2))]
    flags = np.zeros((n, 5), dtype=int)
    flags[:, 3] = 1 + np.arange(n) // 2
    flags[[0, n - 1], 1] = 1
    known = np.full((n, 4), -1.)
    known[[0, n - 1]] = layout[[0, n - 1]]
    b2b = np.c_[rng.integers(0, n, (4 * n, 2)), rng.uniform(.2, 2., 4 * n)]
    p2b = np.c_[rng.integers(0, 2, 2 * n), rng.integers(0, n, 2 * n), np.ones(2 * n)]
    pins = np.array([[0., 0.], [3. * columns + 5., 3. * rows + 9.]])
    problem = ProblemInput.from_solve(n, np.ones(n), b2b, p2b, pins, flags, known)
    return problem, FixedRooms(rooms, np.arange(n), np.ones((n, 2))), layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON record; never overwrites an existing run")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new run record")
    suites = unittest.defaultTestLoader.loadTestsFromNames(
        ["project.tests.test_fixed_rooms", "project.tests.test_rl_geometry"])
    result = unittest.TextTestRunner(verbosity=1).run(suites)
    records = []
    config = GeometryConfig()
    for n in (21, 70, 120):
        problem, rooms, warm = synthetic_problem(n, 20261122 + n)
        fingerprint = rooms.fingerprint
        before, soft_before, _ = InputObjective(problem).measure(warm)
        out = optimize_geometry(problem, rooms, warm, 5., 20261122, config=config)
        legal = out.status == "ok" and check_layout(problem, out.layout, rooms).is_feasible
        sizes_unchanged = bool(legal and np.array_equal(out.layout[:, 2:], rooms.block_sizes))
        records.append({"name": f"synthetic_fixed_rooms_{n}", "blocks": n, "rooms": len(rooms.rooms),
                        "status": out.status, "hard_legal": bool(legal),
                        "rooms_unchanged": rooms.fingerprint == fingerprint,
                        "sizes_unchanged": sizes_unchanged,
                        "nonworsening_proxy": bool(legal and out.cost <= before + 1e-12),
                        "cost_before": before, "cost_after": out.cost,
                        "soft_before": asdict(soft_before),
                        "soft_after": None if out.soft_violations is None else asdict(out.soft_violations),
                        "elapsed_seconds": out.elapsed_seconds, "diagnostics": out.diagnostics})
        print(json.dumps({k: records[-1][k] for k in ("blocks", "status", "hard_legal", "elapsed_seconds")}), flush=True)
    folder = Path(__file__).resolve().parent
    root = folder.parents[5]
    paths = sorted(folder.glob("*.py")) + sorted((folder.parent / "v001_lp_geometry").glob("*.py"))
    paths += [root / name for name in ("project/ml/layout_refinement/geometry.py",
        "project/ml/layout_refinement/requirements-geometry.txt", "project/tests/test_rl_geometry.py",
        "project/tests/test_fixed_rooms.py")]
    passed = result.wasSuccessful() and all(all(r[k] for k in
        ("hard_legal", "rooms_unchanged", "sizes_unchanged", "nonworsening_proxy")) for r in records)
    report = {"schema_version": 2, "scope": "Synthetic fixed rooms only; no official samples or model weights",
              "timestamp_utc": datetime.now(timezone.utc).isoformat(), "passed": passed,
              "python": platform.python_version(), "platform": platform.platform(),
              "dependencies": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "shapely")},
              "unit_tests": {"run": result.testsRun, "failures": len(result.failures),
                             "errors": len(result.errors), "skipped": len(result.skipped)},
              "seed": 20261122, "per_case_budget_seconds": 5., "config": asdict(config),
              "source_sha256": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              "synthetic_cases": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": passed, "unit_tests": report["unit_tests"]}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
