"""Bounded extrapolation, model format and actual-layout scoring contracts."""

from pathlib import Path
import tempfile
import unittest
import numpy as np

from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import POST_FEATURES
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.models import Regressor
from project.ml.layout_refinement.experiments.versions.v014_bounded_quality.models import Forest
from project.ml.layout_refinement.experiments.versions.v014_bounded_quality.search import GuidedTopologyRefiner, GuidedSearchConfig, GuidedSearchBudget
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import synthetic_case
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import SearchConfig
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import AnnealingConfig
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import Policy
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import CalibratedObjective
from project.ml.layout_refinement.geometry import check_layout

ROOT = Path(__file__).resolve().parents[2]


class Reference:
    def predict(self, x):
        return np.tile([np.log(.3), 0.], (len(np.atleast_2d(x)), 1))


class BoundedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(51)
        self.x = rng.normal(size=(48, len(POST_FEATURES)))
        self.y = np.c_[-.1 - .1 * np.tanh(self.x[:, 0]), -.2 + .1 * np.tanh(self.x[:, 1]),
                       -.03 + .01 * np.tanh(self.x[:, 2])]
        self.model = Forest.fit(self.x, self.y, POST_FEATURES, max_depth=3, min_leaf=4, trees=8,
                                metadata=dict(role="post_sizing", training_split="training", blend=1., risk=.5))

    def test_all_trees_remain_inside_training_targets_under_extreme_extrapolation(self):
        queries = np.r_[self.x, np.full((1, len(POST_FEATURES)), -1e12),
                        np.full((1, len(POST_FEATURES)), 1e12)]
        predictions = self.model.tree_predictions(queries)
        self.assertTrue((predictions >= self.y.min(axis=0) - 1e-12).all())
        self.assertTrue((predictions <= self.y.max(axis=0) + 1e-12).all())
        self.assertGreater(float(predictions.std(axis=0).max()), 0.)

    def test_roundtrip_and_cross_family_rejection(self):
        with tempfile.TemporaryDirectory(prefix=".tmp-forest-", dir=ROOT / "project") as folder:
            path = Path(folder) / "forest.npz"
            self.model.save(path)
            loaded = Forest.load(path, POST_FEATURES)
            np.testing.assert_allclose(loaded.tree_predictions(self.x), self.model.tree_predictions(self.x))
            with self.assertRaises(ValueError):
                Regressor.load(path, POST_FEATURES, "post_sizing")
            with self.assertRaises(ValueError):
                Forest.load(path, POST_FEATURES[::-1])
            with self.assertRaises(ValueError):
                self.model.save(path)

    def test_nonfinite_observations_rejected(self):
        with self.assertRaises(ValueError):
            self.model.predict(np.full((1, len(POST_FEATURES)), np.nan))

    def test_live_search_returns_measured_cost_and_records_ensemble_spread(self):
        problem, initial = synthetic_case(8, 51)
        runner = GuidedTopologyRefiner(Policy(seed=3), Reference(), self.model,
                                      GuidedSearchConfig(finalists=1, candidate_pool=16),
                                      geometry_config=SearchConfig(size_trials=2),
                                      annealing=AnnealingConfig(proposals=12, lp_trials=4))
        result = runner.refine(problem, initial, GuidedSearchBudget(max_seconds=15., max_fast_scores=32,
                                                                  max_sizing_evaluations=2, max_geometry_calls=8))
        self.assertTrue(check_layout(problem, result.layout).is_feasible)
        self.assertAlmostEqual(result.best_cost, CalibratedObjective(problem, Reference()).measure(result.layout)[0])
        self.assertEqual(result.diagnostics["quality_model_format"], Forest.format)
        passes = [r for r in result.diagnostics["sizing_passes"] if r["role"] == "finalist"]
        self.assertTrue(passes)
        self.assertGreaterEqual(passes[0]["prediction_spread"], 0.)
