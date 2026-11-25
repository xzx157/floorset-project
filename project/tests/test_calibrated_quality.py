"""Official score consistency, model isolation and pre-sizing prediction contracts."""

from dataclasses import replace
import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import synthetic_case
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import SearchConfig
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import AnnealingConfig
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.environment import TopologyEnvironment
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import Policy
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.environment import CalibratedEnvironment
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import REFERENCE_FEATURES, POST_FEATURES, reference_features
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.models import Regressor, grouped_fit
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import CalibratedObjective
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import GuidedSearchConfig, GuidedSearchBudget, GuidedTopologyRefiner
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.sizing import ScreeningObjective, evaluate_sizes

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "iccad2026contest"))
from iccad2026_evaluate import compute_cost


class Reference:
    def predict(self, x):
        return np.tile([math.log(.3), math.log(1.02)], (len(np.atleast_2d(x)), 1))


class Prediction:
    metadata = {"blend": 1.}

    def predict(self, x):
        return np.tile([-.05, -.1, -.01], (len(x), 1))


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.problem, self.initial = synthetic_case(8, 52)

    def test_matches_official_cost_including_saturation_and_zero_gaps(self):
        objective = CalibratedObjective(self.problem, references=(10., 100.))
        for wire in (0., 5., 10., 12., 30., 1e6):
            for area in (0., 50., 100., 200., 1e6):
                for soft in (0., .25, 1.):
                    actual = float(objective.from_metrics(wire, area, soft))
                    expected = compute_cost(wire / 10 - 1, area / 100 - 1, soft, 1., True)
                    self.assertAlmostEqual(actual, expected, places=12)
        self.assertEqual(float(objective.from_metrics(5., 50., 0.)), 1.)

    def test_previously_wrong_geometry_soft_tradeoff_is_rejected(self):
        objective = CalibratedObjective(self.problem, references=(10., 100.))
        first, second = (10., 100., .2), (15., 120., .1)
        old = lambda x: (1 + .5 * (x[0] / 1000 + x[1] / 100)) * math.exp(2 * x[2])
        self.assertLess(old(second), old(first))
        self.assertGreater(float(objective.from_metrics(*second)), float(objective.from_metrics(*first)))

    def test_references_are_frozen_and_identified_per_problem(self):
        objective = CalibratedObjective(self.problem, Reference())
        before = objective.objective_id
        objective.measure(self.initial.layout)
        changed = self.initial.layout.copy()
        changed[:, :2] *= 2
        objective.measure(changed)
        self.assertEqual(objective.objective_id, before)
        with self.assertRaises(ValueError):
            CalibratedObjective(self.problem, references=(0., 1.))

    def test_fast_sizing_and_authoritative_measure_have_same_cost(self):
        env = CalibratedEnvironment(self.problem, self.initial.layout, 2., Reference())
        screen = ScreeningObjective(env.objective)
        self.assertAlmostEqual(screen.measure(env.root.raw), env.objective.measure(env.root.raw)[0], places=11)

    def test_greedy_and_annealed_geometry_return_the_calibrated_score(self):
        import time
        env = CalibratedEnvironment(self.problem, self.initial.layout, 2., Reference())
        outcome = evaluate_sizes(env, env.legacy.initial, SearchConfig(size_trials=2),
                                 AnnealingConfig(proposals=12, lp_trials=4), 4, time.perf_counter() + 15., 1., 0)
        self.assertIsNotNone(outcome.layout)
        self.assertTrue(check_layout(self.problem, outcome.layout).is_feasible)
        self.assertAlmostEqual(outcome.cost, env.objective.measure(outcome.layout)[0], places=11)


class ObservationTests(unittest.TestCase):
    def test_free_reference_coordinates_never_enter_input_features(self):
        flags = np.zeros((3, 5))
        a = ProblemInput.from_solve(3, [1., 2., 3.], [], [], [], flags, np.ones((3, 4)))
        b = ProblemInput.from_solve(3, [1., 2., 3.], [], [], [], flags, np.full((3, 4), 83.))
        np.testing.assert_array_equal(reference_features(a), reference_features(b))

    def test_actor_observations_are_unchanged_by_quality_calibration_and_prediction(self):
        problem, initial = synthetic_case(21, 52)
        env = CalibratedEnvironment(problem, initial.layout, 2., Reference(), Prediction())
        old = TopologyEnvironment(problem, initial.layout, 2.)
        before = env.root.snapshot.features.copy()
        env.set_baseline(initial.layout)
        np.testing.assert_allclose(env.root.snapshot.features, old.features(env.state(env.root), 0.), atol=1e-12)
        np.testing.assert_array_equal(before, env.root.snapshot.features)
        nodes, actions = env.candidates(env.root, 16, 8, 1024, 32, np.random.default_rng(3), lambda: False)
        self.assertGreater(len(nodes), 8)
        self.assertEqual(env.observations(nodes).shape, (len(nodes), len(POST_FEATURES)))
        self.assertEqual(env.move_features(env.root, nodes, actions, 8).shape, (len(nodes), 36))
        for node in nodes:
            self.assertAlmostEqual(node.snapshot.cost, float(env.objective.from_metrics(*node.predicted_metrics)))

    def test_prediction_cannot_be_requested_before_initial_sizing_context(self):
        problem, initial = synthetic_case(8, 52)
        env = CalibratedEnvironment(problem, initial.layout, 2., Reference(), Prediction())
        with self.assertRaisesRegex(ValueError, "complete initial sizing"):
            env.observations([env.root])


class ModelTests(unittest.TestCase):
    def test_roundtrip_schema_and_role_and_nonfinite_guards(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(80, len(REFERENCE_FEATURES)))
        y = x[:, :2] * .2
        model = Regressor.fit(x, y, REFERENCE_FEATURES, metadata=dict(role="reference", training_split="training"))
        with tempfile.TemporaryDirectory(prefix=".tmp-quality-", dir=ROOT / "project") as folder:
            path = Path(folder) / "model.npz"
            model.save(path)
            loaded = Regressor.load(path, REFERENCE_FEATURES, "reference")
            np.testing.assert_allclose(model.predict(x), loaded.predict(x))
            with self.assertRaises(ValueError):
                model.save(path)
            with self.assertRaises(ValueError):
                Regressor.load(path, POST_FEATURES, "reference")
            with self.assertRaises(ValueError):
                Regressor.load(path, REFERENCE_FEATURES, "post_sizing")
        with self.assertRaises(ValueError):
            model.predict(np.full((1, len(REFERENCE_FEATURES)), np.nan))

    def test_training_holdout_uses_whole_groups(self):
        rng = np.random.default_rng(1)
        groups = np.repeat(np.arange(20), 4)
        x = rng.normal(size=(80, len(REFERENCE_FEATURES)))
        _, evidence = grouped_fit(x, x[:, :2], groups, REFERENCE_FEATURES,
                                  dict(role="reference", training_split="training"))
        self.assertEqual(evidence["heldout_rows"], 4 * len(evidence["heldout_groups"]))
        self.assertEqual(evidence["training_rows"] + evidence["heldout_rows"], len(x))


class SearchTests(unittest.TestCase):
    def test_zero_budget_returns_initial_with_calibrated_cost(self):
        problem, initial = synthetic_case(8, 52)
        runner = GuidedTopologyRefiner(Policy(seed=3), Reference(), Prediction())
        result = runner.refine(problem, initial, GuidedSearchBudget(max_seconds=0.))
        np.testing.assert_array_equal(result.layout, initial.layout)
        self.assertEqual(result.best_cost, CalibratedObjective(problem, Reference()).measure(initial.layout)[0])
        self.assertTrue(result.objective_id.startswith("predicted_reference_gap/"))

    def test_live_search_final_cost_is_actual_not_predicted(self):
        problem, initial = synthetic_case(8, 52)
        config = GuidedSearchConfig(finalists=1, candidate_pool=16, search_fraction=.2)
        runner = GuidedTopologyRefiner(Policy(seed=3), Reference(), Prediction(), config,
                                      geometry_config=SearchConfig(size_trials=2),
                                      annealing=AnnealingConfig(proposals=12, lp_trials=4))
        result = runner.refine(problem, initial, GuidedSearchBudget(max_seconds=15., max_fast_scores=32,
                                                                  max_sizing_evaluations=2, max_geometry_calls=8))
        self.assertTrue(check_layout(problem, result.layout).is_feasible)
        self.assertAlmostEqual(result.best_cost, CalibratedObjective(problem, Reference()).measure(result.layout)[0])
        self.assertFalse(result.diagnostics["critic_used"])
        self.assertGreater(result.fast_scores, 8)
        self.assertEqual(result.diagnostics["fast_score"], "predicted_post_sizing")
        with self.assertRaises(ValueError):
            GuidedTopologyRefiner(Policy(seed=3), Reference())
