"""Contracts for replay-Q features and raw-protected quotas."""

from pathlib import Path
import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v033_replay_q.features import (
    candidate_context,
)
from project.ml.layout_refinement.experiments.versions.v033_replay_q.search import (
    _q_children,
    q_finalists,
)


class _Node:
    def __init__(self, index, raw_cost, *, depth=1):
        self.index = index
        self.raw_cost = float(raw_cost)
        self.raw = np.asarray([float(index), 0., 0., 0.])
        self.actor_features = np.arange(45, dtype=float) + index
        self.topology = index
        self.depth = depth
        self.origin = "swap"
        self.q_score = float(index)


class _Policy:
    parameters = {"actor_w": np.zeros((45, 2))}

    def _network(self, name, features):
        return None, features[:, 0] * .01


class _Env:
    def __init__(self, nodes):
        self.root = _Node(-1, 0.)
        self.cache = {node.topology: node for node in [self.root] + nodes}


class ReplayQContracts(unittest.TestCase):
    def test_candidate_context_is_finite_and_has_expected_shape(self):
        parent = _Node(-1, 2.)
        nodes = [_Node(index, index + 1) for index in range(4)]
        features = candidate_context(
            parent,
            nodes,
            _Policy(),
            initial_raw=2.,
            best_raw_so_far=1.,
            step=1,
            steps=4,
        )
        self.assertEqual(features.shape, (4, 54))
        self.assertTrue(np.isfinite(features).all())

    def test_q_children_protect_raw_majority_and_add_q_candidates(self):
        nodes = [_Node(index, index + 1) for index in range(8)]
        chosen = _q_children(nodes, 6, 2)
        self.assertEqual(len(chosen), 6)
        self.assertEqual(chosen[:4], nodes[:4])
        self.assertIn(nodes[-1], chosen)
        self.assertIn(nodes[-2], chosen)

    def test_q_finalists_keep_five_raw_nodes(self):
        nodes = [_Node(index, index + 1) for index in range(8)]
        chosen = q_finalists(_Env(nodes), 6, q_slots=1)
        self.assertEqual(chosen[:5], nodes[:5])
        self.assertEqual(chosen[5], nodes[-1])

    def test_v033_source_is_groupflow_free(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v033_replay_q"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("LazyGroupFlowCases", text)
        self.assertNotIn("v014_bounded_quality", text)


if __name__ == "__main__":
    unittest.main()
