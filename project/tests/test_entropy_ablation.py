"""Contracts for PPO entropy ablation diagnostics."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v025_entropy_ablation.audit_entropy import (
    parse_variants,
    policy_stats,
)


class ConstantPolicy:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=float)

    def _network(self, name, features):
        return np.zeros((len(features), 2)), self.scores[: len(features)]


class EntropyAblationContracts(unittest.TestCase):
    def test_parse_variants_requires_unique_names(self):
        with tempfile.TemporaryDirectory() as directory:
            parsed = parse_variants([f"e0={directory}/a.npz", f"e01={directory}/b.npz"])
        self.assertEqual(set(parsed), {"e0", "e01"})
        with self.assertRaises(ValueError):
            parse_variants(["x=a", "x=b"])

    def test_policy_stats_distinguishes_uniform_and_peaked_policies(self):
        menu = dict(
            menu_id="m",
            group="g",
            blocks=40,
            features=np.zeros((4, 45)),
            costs=np.array([2., 1., 3., 4.]),
        )
        uniform = policy_stats(ConstantPolicy([0., 0., 0., 0.]), [menu])
        peaked = policy_stats(ConstantPolicy([10., 0., 0., 0.]), [menu])
        self.assertAlmostEqual(uniform["normalized_entropy"], 1.0)
        self.assertLess(peaked["normalized_entropy"], 0.05)
        self.assertGreater(peaked["mean_max_probability"], 0.99)

    def test_v025_source_is_groupflow_free(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v025_entropy_ablation"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("LazyGroupFlowCases", text)
        self.assertNotIn("v014_bounded_quality", text)


if __name__ == "__main__":
    unittest.main()
