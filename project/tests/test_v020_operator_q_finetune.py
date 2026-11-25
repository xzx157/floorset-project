"""Contract checks for v020-distribution operator-Q fine-tuning."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from project.ml.layout_refinement.experiments.versions.v048_operator_q.policy import OperatorPolicy
from project.ml.layout_refinement.experiments.versions.v048_operator_q.search import (
    FEATURE_NAMES,
    OPERATORS,
)
from project.ml.layout_refinement.experiments.versions.v051_v020_operator_q_finetune.train import (
    fine_tune,
)


class OperatorQFineTuneTests(unittest.TestCase):
    def test_fine_tune_preserves_parent_normalization_and_schema(self):
        rng = np.random.default_rng(19)
        size = len(FEATURE_NAMES)
        batch = (
            rng.normal(size=(24, size)).astype(np.float32),
            rng.integers(len(OPERATORS), size=24).astype(np.int64),
            rng.normal(size=24).astype(np.float32),
            rng.normal(size=(24, size)).astype(np.float32),
            rng.random((24, len(OPERATORS))) > .2,
        )
        with tempfile.TemporaryDirectory() as folder:
            parent_path = Path(folder) / "parent.pt"
            output_path = Path(folder) / "child.pt"
            parent = OperatorPolicy()
            expected_mean = parent.mean.clone()
            expected_scale = parent.scale.clone()
            parent.save(parent_path, {"role": "test-parent"})

            child, trace = fine_tune(
                parent_path,
                batch,
                iterations=2,
                epochs=1,
                gamma=.8,
                rate=1e-3,
                seed=7,
            )
            self.assertEqual(len(trace), 2)
            self.assertTrue(np.isfinite([row["fit_mae"] for row in trace]).all())
            self.assertTrue(torch.equal(child.mean, expected_mean))
            self.assertTrue(torch.equal(child.scale, expected_scale))
            child.save(output_path, {"role": "test-child"})
            loaded = OperatorPolicy.load(output_path)
            self.assertEqual(loaded.net(torch.from_numpy(batch[0])).shape, (24, len(OPERATORS)))


if __name__ == "__main__":
    unittest.main()
