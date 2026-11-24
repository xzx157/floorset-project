"""Contracts for v031 diverse expansion and staged finalists."""

from pathlib import Path
import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v031_balanced_search.search import (
    screening_finalists,
    select_children,
    select_parents,
)


class _Node:
    def __init__(self, index, raw_cost, *, origin="swap", depth=1):
        self.index = index
        self.raw_cost = float(raw_cost)
        self.raw = np.asarray([float(index), 0., 0., 0.])
        self.origin = origin
        self.depth = depth
        self.topology = index


class _Env:
    def __init__(self, nodes):
        self.root = _Node(-1, 0.)
        self.cache = {node.topology: node for node in [self.root] + nodes}


class BalancedSearchContracts(unittest.TestCase):
    def test_parent_selection_keeps_raw_and_depth_representatives(self):
        nodes = [
            _Node(0, 1., origin="swap", depth=1),
            _Node(1, 2., origin="grow", depth=5),
            _Node(2, 3., origin="swap", depth=2),
            _Node(3, 4., origin="shrink", depth=3),
        ]
        chosen = select_parents({node.topology: node for node in nodes}, 3)
        self.assertIn(nodes[0], chosen)
        self.assertIn(nodes[1], chosen)
        self.assertEqual(len({node.origin for node in chosen}), 3)

    def test_child_selection_protects_half_raw_and_origins(self):
        nodes = [
            _Node(0, 1., origin="swap"),
            _Node(1, 2., origin="swap"),
            _Node(2, 3., origin="grow"),
            _Node(3, 4., origin="shrink"),
            _Node(4, 5., origin="swap_fb"),
            _Node(5, 6., origin="guided_swap"),
        ]
        chosen = select_children(nodes, 4)
        self.assertEqual(len(chosen), 4)
        self.assertEqual(chosen[:2], nodes[:2])
        self.assertGreaterEqual(len({node.origin for node in chosen}), 3)

    def test_screening_basket_is_deduplicated_and_raw_protected(self):
        nodes = [_Node(index, index + 1) for index in range(12)]
        selected = screening_finalists(_Env(nodes), 8)
        self.assertEqual(len(selected), 8)
        self.assertEqual(len({id(node) for node in selected}), 8)
        self.assertEqual(selected[:4], nodes[:4])

    def test_v031_source_is_groupflow_free(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v031_balanced_search"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("LazyGroupFlowCases", text)
        self.assertNotIn("v014_bounded_quality", text)


if __name__ == "__main__":
    unittest.main()
