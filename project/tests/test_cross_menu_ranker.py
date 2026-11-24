"""Contracts for cross-menu candidate quality ranking."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import json

import numpy as np

from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.cross_ranking import (
    load_groups,
)
from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.guide import (
    CrossMenuGuide,
    HybridGuide,
)


@dataclass(eq=False)
class FakeNode:
    raw: np.ndarray
    raw_cost: float
    depth: int
    actor_features: np.ndarray
    topology: tuple


class FakePolicy:
    format = "ecbl_ppo/v3"
    def _network(self, name, features):
        self.last_name = name
        return np.zeros((len(features), 2)), np.asarray(features)[:, 0]


class CrossMenuContracts(unittest.TestCase):
    def test_labels_merge_menus_within_original_case(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.jsonl"
            rows = [
                dict(group="g", menu_id="m1", blocks=40, features=[1.] * 45, post_sizing_cost=2.),
                dict(group="g", menu_id="m2", blocks=40, features=[2.] * 45, post_sizing_cost=1.),
                dict(group="h", menu_id="m3", blocks=120, features=[3.] * 45, post_sizing_cost=3.),
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            groups = load_groups(path)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["group"], "g")
        self.assertEqual(groups[0]["features"].shape, (2, 45))

    def test_cross_menu_shortlist_uses_global_actor_score(self):
        guide = object.__new__(CrossMenuGuide)
        guide.policy = FakePolicy()
        guide.actor_slots = 2
        guide.actor_window = 6
        root = object()
        nodes = [
            FakeNode(
                raw=np.array([[index, 0., 1., 1.]]),
                raw_cost=float(index),
                depth=1,
                actor_features=np.array([float(index)] + [0.] * 44),
                topology=("n", index),
            )
            for index in range(6)
        ]
        env = SimpleNamespace(root=root, cache={node.topology: node for node in nodes})
        selected = guide._shortlist(env, 4)
        self.assertEqual([node.topology for node in selected[:3]], [("n", 0), ("n", 5), ("n", 4)])
        self.assertEqual(len(selected), 4)

    def test_hybrid_shortlist_keeps_raw_local_and_cross_slots(self):
        local = FakePolicy()
        cross = FakePolicy()
        guide = object.__new__(HybridGuide)
        guide.policy = local
        guide.cross_policy = cross
        guide.actor_window = 8
        root = object()
        nodes = [
            FakeNode(
                raw=np.array([[index, 0., 1., 1.]]),
                raw_cost=float(index),
                depth=1,
                actor_features=np.array([float(index)] + [0.] * 44),
                topology=("n", index),
            )
            for index in range(8)
        ]
        for index, node in enumerate(nodes):
            node.prior = -float(index)
        env = SimpleNamespace(root=root, cache={node.topology: node for node in nodes})
        selected = guide._shortlist(env, 6)
        self.assertEqual(len(selected), 6)
        self.assertEqual({node.topology for node in selected[:4]}, {("n", i) for i in range(4)})
        self.assertIn(("n", 4), {node.topology for node in selected})
        self.assertIn(("n", 7), {node.topology for node in selected})

    def test_v024_source_is_groupflow_free(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v024_cross_menu_ranker"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("LazyGroupFlowCases", text)
        self.assertNotIn("v014_bounded_quality", text)
        self.assertNotIn("post_sizing_model", text)


if __name__ == "__main__":
    unittest.main()
