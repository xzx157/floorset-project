"""Check the ECBL workflow and compare dense and endpoint-only schedules on synthetic inputs."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import unittest

import numpy as np
import scipy

from .cases import synthetic_case
from .search import SearchBudget, TopologyRefiner
from ..v002_fixed_rooms.checks import check_layout


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="write a new summary")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new validation output")
    suite = unittest.defaultTestLoader.loadTestsFromNames([
        "project.tests.test_ecbl_ppo", "project.tests.test_fixed_rooms", "project.tests.test_rl_geometry",
        "project.tests.test_experiment_store"])
    tests = unittest.TextTestRunner().run(suite)
    runner = TopologyRefiner.from_checkpoint(args.checkpoint)
    h = runner.config.steps_per_episode
    records = []
    for n in (21, 70, 120):
        seed = 19000 + n
        p, initial = synthetic_case(n, seed)
        budget = SearchBudget(max_steps=3*h, max_episodes=3, max_geometry_calls=(3*h+1)*runner.config.size_trials,
                              seed=seed, max_seconds=120., geometry_max_seconds=5.)
        dense, _, _ = runner.collect(p, initial, budget)
        sparse = runner.refine(p, initial, budget)
        def summary(r):
            return dict(steps=r.steps, episodes=r.episodes, evaluations=r.evaluations, lp_calls=r.lp_calls,
                        geometry_calls=r.geometry_calls, best_cost=r.best_cost, seconds=r.elapsed_seconds,
                        hard_legal=check_layout(p, r.layout).is_feasible, stop_reason=r.stop_reason)
        same = np.array_equal(dense.layout, sparse.layout)
        passed = (same and dense.steps == sparse.steps == 3*h and dense.evaluations == dense.steps+1
                  and sparse.evaluations == sparse.episodes == 3 and check_layout(p, sparse.layout).is_feasible
                  and sparse.best_cost <= sparse.initial_cost and sparse.feasible_endpoints == 3)
        record = dict(blocks=n, seed=seed, initial_cost=sparse.initial_cost, same_best_layout=bool(same),
                      passed=bool(passed), dense=summary(dense), sparse=summary(sparse))
        records.append(record)
        print(json.dumps(record), flush=True)
    folder = Path(__file__).resolve().parent
    root = folder.parents[5]
    sources = list(folder.glob("*.py")) + [folder/"DESIGN.md"]
    for version in ("v001_lp_geometry", "v002_fixed_rooms"):
        sources += sorted((folder.parent/version).glob("*.py"))
    sources += [root/p for p in ("project/ml/layout_refinement/search.py",
                "project/ml/initial_placement/experiments/versions/v023_topology_ppo/my_optimizer.py",
                "project/ml/initial_placement/experiments/versions/v023_topology_ppo/CHECKPOINTS.json",
                "project/tests/test_ecbl_ppo.py", "project/tests/test_fixed_rooms.py", "project/tests/test_rl_geometry.py",
                "project/scripts/experiment_store.py", "project/scripts/test_optimizer.py", "project/tests/test_experiment_store.py")]
    report = dict(schema_version=3, scope="Synthetic only. No official data or v020 weights.",
                  passed=tests.wasSuccessful() and all(r["passed"] for r in records),
                  unit_tests=dict(run=tests.testsRun, failures=len(tests.failures), errors=len(tests.errors)),
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  checkpoint_sha256=sha256(args.checkpoint), checkpoint_metadata=runner.policy.metadata,
                  config=asdict(runner.config), cases=records, source_newlines="LF",
                  source_sha256={p.relative_to(root).as_posix():
                                 hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                                 for p in sorted(sources)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
