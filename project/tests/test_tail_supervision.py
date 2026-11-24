"""Contracts for v029 tail-cache supervision and finalist selection."""

from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v029_tail_supervision.guide import (
    GatedTailGuide,
    TailAwareGuide,
    TailValueGuide,
)
from project.ml.layout_refinement.experiments.versions.v029_tail_supervision.tail_ranking import (
    evaluate_tail_groups,
    load_tail_groups,
)


class _Node:
    def __init__(self, index, raw_cost):
        self.index = index
        self.raw_cost = raw_cost
        self.raw = np.asarray([float(index), 0., 0., 0.])
        self.topology = index
        self.depth = 1
        self.prior = 0.
        self.actor_features = np.asarray([float(index)], dtype=float)


class _Policy:
    def _network(self, name, features):
        return None, -np.abs(features[:, 0] - 8.)


class _Env:
    def __init__(self, nodes):
        self.root = None
        self.cache = {node.topology: node for node in nodes}


class TailSupervisionContracts(unittest.TestCase):
    def test_tail_guide_protects_raw_five_and_uses_tail_window(self):
        nodes = [_Node(index, float(index)) for index in range(16)]
        guide = TailAwareGuide.__new__(TailAwareGuide)
        guide.actor_slots = 1
        guide.tail_start = 6
        guide.tail_end = 16
        guide.policy = _Policy()
        selected = guide._shortlist(_Env(nodes), 6)
        self.assertEqual([node.index for node in selected[:5]], [0, 1, 2, 3, 4])
        self.assertEqual(selected[5].index, 8)
        self.assertNotIn(selected[5], selected[:5])

    def test_tail_loader_preserves_stored_full_cache_rank(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.jsonl"
            rows = []
            for index, rank in enumerate((12, 1, 6)):
                rows.append(
                    dict(
                        group="g",
                        parent=f"p{index}",
                        features=[float(index)],
                        raw_cost=float(index + 1),
                        post_sizing_cost=float(3 - index),
                        blocks=60,
                        raw_rank=rank,
                    )
                )
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            groups = load_tail_groups([path])
        self.assertEqual(groups[0]["raw_ranks"].tolist(), [12, 1, 6])
        metrics = evaluate_tail_groups(_Policy(), groups)
        self.assertIn("top6_recall", metrics)

    def test_tail_value_guide_requires_recovery_role(self):
        value = type("Value", (), {"metadata": {}})()
        with self.assertRaises(ValueError):
            TailValueGuide(None, None, value, actor_slots=1)

    def test_gated_tail_guide_requires_recovery_role(self):
        classifier = type("Value", (), {"metadata": {}})()
        with self.assertRaises(ValueError):
            GatedTailGuide(None, None, classifier)

    def test_v029_source_is_groupflow_free(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v029_tail_supervision"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("LazyGroupFlowCases", text)
        self.assertNotIn("v014_bounded_quality", text)


if __name__ == "__main__":
    unittest.main()
