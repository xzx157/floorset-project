"""Contracts for long-horizon local topology search."""

from pathlib import Path
import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v036_local_walk.walk import (
    finalists,
    local_walk,
)


class _Node:
    def __init__(self, index, raw_cost):
        self.index = index
        self.raw_cost = float(raw_cost)
        self.raw = np.asarray([float(index), 0., 0., 0.])
        self.depth = 1
        self.topology = index


class _Guide:
    q_model = None


class _Env:
    def __init__(self, nodes):
        self.root = _Node(-1, 0.)
        self.cache = {node.topology: node for node in [self.root] + nodes}


class LocalWalkContracts(unittest.TestCase):
    def test_finalists_are_raw_ordered_and_root_excluded(self):
        nodes = [_Node(2, 2.), _Node(1, 1.), _Node(3, 3.)]
        selected = finalists(_Env(nodes), 2)
        self.assertEqual([node.index for node in selected], [1, 2])

    def test_v036_source_uses_accept_reject_walk(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v036_local_walk"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertIn("accepted", text)
        self.assertIn("rejected", text)
        self.assertIn("local_walk", text)

    def test_local_walk_rejects_invalid_mode(self):
        with self.assertRaisesRegex(ValueError, "mode must be"):
            local_walk(_Env([]), _Guide(), mode="invalid")


if __name__ == "__main__":
    unittest.main()
