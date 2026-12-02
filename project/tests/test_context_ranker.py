"""Contracts for v032 context-ranker predictions and finalist selection."""

from pathlib import Path
import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v032_context_ranker.guide import (
    ContextGuide,
)


class _Ranker:
    metadata = {"role": "tail_recovery"}

    def score(self, features):
        return features[:, 0]


class _Node:
    def __init__(self, index):
        self.index = index
        self.raw_cost = float(index)
        self.raw = np.asarray([float(index), 0., 0., 0.])
        self.origin = "swap"
        self.depth = 1
        self.topology = index
        self.prior = 0.
        self.actor_features = np.arange(45, dtype=float) + index


class _Policy:
    def _network(self, name, features):
        return None, -features[:, 0]


class _Env:
    def __init__(self, nodes):
        self.root = _Node(0)
        self.cache = {node.topology: node for node in [self.root] + nodes}


class ContextRankerContracts(unittest.TestCase):
    def test_context_guide_rejects_wrong_role(self):
        ranker = type("Ranker", (), {"metadata": {}})()
        with self.assertRaises(ValueError):
            ContextGuide(None, None, ranker)

    def test_v032_source_is_groupflow_free(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v032_context_ranker"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("LazyGroupFlowCases", text)
        self.assertNotIn("v014_bounded_quality", text)


if __name__ == "__main__":
    unittest.main()
