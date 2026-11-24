"""Contracts for randomized legal starts and equal-LP aggregation."""

from pathlib import Path
import unittest

from project.ml.layout_refinement.experiments.versions.v035_random_start.audit_p0p import (
    aggregate,
)


class RandomStartContracts(unittest.TestCase):
    def test_aggregate_reports_search_and_start_effects(self):
        rows = [
            dict(
                blocks=40,
                groupflow=4.5,
                reference_search=4.2,
                random_initial=5.0,
                random_search=4.4,
            ),
            dict(
                blocks=80,
                groupflow=5.0,
                reference_search=4.5,
                random_initial=5.8,
                random_search=4.7,
            ),
        ]
        result = aggregate(rows)
        self.assertEqual(result["reference_search"]["wins_vs_groupflow"], 2)
        self.assertEqual(result["random_search_vs_random_initial"]["wins"], 2)
        self.assertEqual(result["random_search"]["losses_vs_reference_search"], 2)

    def test_v035_source_uses_random_legal_walk(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v035_random_start"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertIn("random_legal_walk", text)
        self.assertIn("topology.edits", text)


if __name__ == "__main__":
    unittest.main()
