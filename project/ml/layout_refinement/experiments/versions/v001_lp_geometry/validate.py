"""Reproducible synthetic checks only; never loads official FloorSet samples."""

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

from .contracts import GeometryConfig, ProblemInput
from .checks import check_layout
from .geometry import optimize_geometry
from .objective import InputObjective
from .topology import extract_topology


def synthetic_problem(n, seed):
    rng = np.random.default_rng(seed)
    ids = np.arange(n)
    columns = int(np.ceil(np.sqrt(n)))
    layout = np.c_[4. + 3 * (ids % columns), 8. + 3 * (ids // columns),
                   np.ones(n), np.ones(n)].astype(float)
    flags = np.zeros((n, 5), dtype=int)
    flags[[0, n - 1], 1] = 1
    flags[:, 3] = 1 + ids // 5
    known = np.full((n, 4), -1.)
    known[[0, n - 1]] = layout[[0, n - 1]]
    b2b = np.c_[rng.integers(0, n, (4 * n, 2)), rng.uniform(.2, 2., 4 * n)]
    p2b = np.c_[rng.integers(0, 2, 2 * n), rng.integers(0, n, 2 * n), np.ones(2 * n)]
    pins = np.array([[0., 0.], [3. * columns + 5., 3. * columns + 9.]])
    return ProblemInput.from_solve(n, np.ones(n), b2b, p2b, pins, flags, known), layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; existing records are not overwritten")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new run record")
    suite = unittest.defaultTestLoader.loadTestsFromName("project.tests.test_rl_geometry")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    records = []
    config = GeometryConfig()
    for n in (21, 70, 120):
        problem, layout = synthetic_problem(n, 20261122 + n)
        topology = extract_topology(layout)
        objective = InputObjective(problem)
        before, soft_before, _ = objective.measure(layout)
        out = optimize_geometry(problem, topology, layout, 5., 20261122, config=config)
        checked = out.status == "ok" and check_layout(problem, out.layout, topology).is_feasible
        records.append({"name": f"synthetic_grid_{n}", "blocks": n, "status": out.status,
                        "hard_legal": bool(checked), "cost_before": before, "cost_after": out.cost,
                        "nonworsening_proxy": bool(checked and out.cost <= before + 1e-12),
                        "soft_before": asdict(soft_before),
                        "soft_after": None if out.soft_violations is None else asdict(out.soft_violations),
                        "elapsed_seconds": out.elapsed_seconds, "diagnostics": out.diagnostics})
        print(json.dumps({"blocks": n, "status": out.status, "hard_legal": bool(checked),
                          "elapsed_seconds": out.elapsed_seconds}), flush=True)
    folder = Path(__file__).resolve().parent
    root = folder.parents[5]
    paths = sorted(folder.glob("*.py")) + [root / "project/ml/layout_refinement/geometry.py",
        root / "project/ml/layout_refinement/requirements-geometry.txt", root / "project/tests/test_rl_geometry.py"]
    passed = result.wasSuccessful() and all(r["hard_legal"] and r["nonworsening_proxy"] for r in records)
    report = {"schema_version": 1, "scope": "Synthetic checks only; no official samples or model weights",
              "timestamp_utc": datetime.now(timezone.utc).isoformat(), "passed": passed,
              "python": platform.python_version(), "platform": platform.platform(),
              "dependencies": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "shapely")},
              "unit_tests": {"run": result.testsRun, "failures": len(result.failures),
                             "errors": len(result.errors), "skipped": len(result.skipped)},
              "seed": 20261122, "per_case_budget_seconds": 5., "config": asdict(config),
              "source_sha256": {str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in paths}, "synthetic_cases": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": passed, "unit_tests": report["unit_tests"],
                      "cases": [{k: r[k] for k in ("blocks", "status", "elapsed_seconds", "hard_legal")}
                                for r in records]}, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
