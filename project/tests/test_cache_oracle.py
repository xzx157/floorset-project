"""Contracts for deterministic P0I candidate baskets."""

from pathlib import Path
import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v028_cache_oracle.basket import (
    mixed_basket,
    unique_geometries,
)


class _Node:
    def __init__(self, index, raw_cost, *, origin="swap", depth=1):
        self.index = index
        self.raw_cost = raw_cost
        self.raw = np.asarray([float(index), 0., 0., 0.])
        self.origin = origin
        self.depth = depth
        self.topology = index
        self.actor_features = np.asarray([index, raw_cost], dtype=float)


class _Policy:
    def _network(self, name, features):
        self.name = name
        return None, features[:, 0]


class _Environment:
    def __init__(self, nodes):
        self.root = _Node(-1, 0.)
        self.cache = {node.topology: node for node in [self.root] + nodes}


class CacheOracleContracts(unittest.TestCase):
    def test_unique_geometries_deduplicate_and_order_by_raw_cost(self):
        first = _Node(1, 2.)
        duplicate = _Node(2, 3.)
        duplicate.raw = first.raw.copy()
        second = _Node(3, 1.)
        nodes = unique_geometries(_Environment([first, duplicate, second]))
        self.assertEqual([node.index for node in nodes], [3, 1])

    def test_mixed_basket_protects_raw_and_actor_choices(self):
        nodes = [_Node(index, float(index + 1)) for index in range(12)]
        basket = mixed_basket(nodes, _Policy(), 6, raw_guard=2, actor_guard=2, seed=3)
        selected = [node for node, _ in basket]
        self.assertEqual(len(selected), 6)
        self.assertEqual(len({id(node) for node in selected}), 6)
        self.assertEqual([node.index for node in selected[:2]], [0, 1])
        self.assertEqual([node.index for node in selected[2:4]], [11, 10])
        self.assertTrue(all(source for _, source in basket))

    def test_v028_source_is_groupflow_free(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v028_cache_oracle"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("LazyGroupFlowCases", text)
        self.assertNotIn("v014_bounded_quality", text)


if __name__ == "__main__":
    unittest.main()
