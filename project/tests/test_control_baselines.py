"""Contracts for equal-LP topology-control baselines."""

from pathlib import Path
import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v030_control_baselines.audit_p0k import (
    random_rollout,
)


class _Node:
    def __init__(self, topology, depth=0):
        self.topology = topology
        self.depth = depth


class _Env:
    def __init__(self):
        self.root = _Node(0)
        self.cache = {0: self.root}
        self.counts = {"fast_scores": 0, "topology_trials": 0}

    def candidates(self, parent, pool, guided, trials, score_limit, rng, expired):
        nodes = []
        for index in range(4):
            topology = parent.topology * 10 + index + 1
            node = _Node(topology, parent.depth + 1)
            self.cache[topology] = node
            nodes.append(node)
            self.counts["fast_scores"] += 1
            self.counts["topology_trials"] += 1
        return nodes, []


class _Guide:
    class Config:
        candidate_pool = 4
        guided_swaps = 1
        max_depth = 10
        children_per_expansion = 2
        frontier_limit = 4

    config = Config()


class ControlBaselineContracts(unittest.TestCase):
    def test_random_rollout_is_seeded_and_respects_fast_budget(self):
        first = _Env()
        second = _Env()
        one = random_rollout(first, _Guide(), 8, np.random.default_rng(3), proposal_seed=9)
        two = random_rollout(second, _Guide(), 8, np.random.default_rng(3), proposal_seed=9)
        self.assertEqual(one, two)
        self.assertEqual(one["fast_scores"], 8)
        self.assertEqual(one["expansions"], 2)
        self.assertLessEqual(len(first.cache), 9)

    def test_v030_source_is_groupflow_free(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v030_control_baselines"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("LazyGroupFlowCases", text)
        self.assertNotIn("v014_bounded_quality", text)


if __name__ == "__main__":
    unittest.main()
