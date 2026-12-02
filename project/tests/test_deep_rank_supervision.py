"""Contracts for deep multi-parent ranking labels."""

from pathlib import Path
import tempfile
import unittest
import json

import numpy as np

from project.ml.layout_refinement.experiments.versions.v027_deep_rank_supervision.deep_labels import (
    _parent_priority,
)
from project.ml.layout_refinement.experiments.versions.v027_deep_rank_supervision.train_deep import (
    load_combined,
)


class DeepRankContracts(unittest.TestCase):
    def test_parent_priority_prefers_less_used_depth_and_origin(self):
        shallow = type("Node", (), {"depth": 0, "origin": "initial", "raw_cost": 1.0})()
        deeper = type("Node", (), {"depth": 2, "origin": "swap", "raw_cost": 99.0})()
        priority = _parent_priority(deeper, {0: 3, 2: 0}, {"initial": 9, "swap": 1})
        self.assertLess(priority, _parent_priority(shallow, {0: 3, 2: 0}, {"initial": 9, "swap": 1}))

    def test_combined_labels_deduplicate_across_files(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "a.jsonl"
            second = Path(directory) / "b.jsonl"
            row = dict(
                group="g",
                menu_id="m",
                parent="p",
                blocks=40,
                features=[1.] * 45,
                raw_cost=2.,
                post_sizing_cost=1.5,
            )
            other = dict(row, menu_id="m2", parent="p2", features=[2.] * 45, raw_cost=2.5, post_sizing_cost=1.6)
            first.write_text(json.dumps(row) + "\n", encoding="utf-8")
            second.write_text(json.dumps(row) + "\n" + json.dumps(other) + "\n", encoding="utf-8")
            groups = load_combined([first, second])
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["features"].shape, (2, 45))

    def test_v027_source_is_groupflow_free(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v027_deep_rank_supervision"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("LazyGroupFlowCases", text)
        self.assertNotIn("v014_bounded_quality", text)


if __name__ == "__main__":
    unittest.main()
