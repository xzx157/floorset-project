"""Contract checks for topology ranking by final v020-geometry cost."""

import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from project.ml.layout_refinement.experiments.versions.v053_topology_a_ranker.collection import (
    FEATURE_NAMES,
)
from project.ml.layout_refinement.experiments.versions.v053_topology_a_ranker.ranker import (
    BenefitGate,
    LinearResidualRanker,
    TopologyRanker,
)


class TopologyRankerTests(unittest.TestCase):
    def test_checkpoint_round_trip_and_score_shape(self):
        size = len(FEATURE_NAMES)
        model = TopologyRanker(
            np.zeros(size),
            np.ones(size),
            raw_mean=0.,
            raw_scale=1.,
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ranker.pt"
            model.save(path, {"role": "test"})
            loaded, metadata = TopologyRanker.load(path)
        self.assertEqual(metadata["role"], "test")
        features = torch.randn(7, size)
        scores, residual = loaded(features)
        self.assertEqual(scores.shape, (7,))
        self.assertEqual(residual.shape, (7,))
        self.assertTrue(torch.isfinite(scores).all())

    def test_linear_and_gate_checkpoints_round_trip(self):
        size = len(FEATURE_NAMES)
        mean = np.zeros(size)
        scale = np.ones(size)
        with tempfile.TemporaryDirectory() as folder:
            linear_path = Path(folder) / "linear.npz"
            gate_path = Path(folder) / "gate.npz"
            LinearResidualRanker(mean, scale, 0., 1., np.zeros(size)).save(
                linear_path,
                {"role": "linear"},
            )
            BenefitGate(mean, scale, np.zeros(size), 0.).save(
                gate_path,
                {"role": "gate"},
            )
            linear, linear_metadata = LinearResidualRanker.load(linear_path)
            gate, gate_metadata = BenefitGate.load(gate_path)
        self.assertEqual(linear_metadata["role"], "linear")
        self.assertEqual(gate_metadata["role"], "gate")
        features = np.random.default_rng(3).normal(size=(5, size)).astype(np.float32)
        self.assertEqual(linear.rank(features).shape, (5,))
        self.assertEqual(gate.logits(features, 0).shape, (5,))


if __name__ == "__main__":
    unittest.main()
