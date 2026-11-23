"""Predictions occur after graph construction and cannot change frontier scores."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import synthetic_case
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import SearchConfig
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import Policy
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.environment import CalibratedEnvironment
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality import search as parent_search
from project.ml.layout_refinement.experiments.versions.v015_deferred_quality.search import GuidedTopologyRefiner, GuidedSearchConfig, GuidedSearchBudget
from project.ml.layout_refinement.geometry import check_layout


class Reference:
    def predict(self, x):
        return np.tile([np.log(.3), 0.], (len(np.atleast_2d(x)), 1))


class Forecast:
    format = "layout_quality_forest/v1"
    metadata = {"blend": 1., "risk": 1.}

    def __init__(self):
        self.calls, self.rows, self.hook = 0, 0, None

    def tree_predictions(self, x):
        if self.hook:
            self.hook()
        self.calls += 1
        self.rows += len(x)
        result = np.zeros((2, len(x), 3))
        result[:, :, :2] = -.1
        return result


class DeferredTests(unittest.TestCase):
    def setUp(self):
        self.problem, self.initial = synthetic_case(8, 64)
        self.model = Forecast()

    def test_raw_frontier_and_single_late_batch_prediction(self):
        runner = GuidedTopologyRefiner(Policy(seed=3), Reference(), self.model,
                                      GuidedSearchConfig(finalists=2, candidate_pool=16),
                                      geometry_config=SearchConfig(size_trials=2))
        calls = []

        def evaluate(env, state, *args):
            calls.append(env.counts["fast_scores"])
            for node in env.cache.values():
                self.assertEqual(node.snapshot.cost, node.raw_cost)
            return SimpleNamespace(layout=state.raw.copy(), cost=env.objective.measure(state.raw)[0],
                                   calls=1, lp_calls=1, trials=1, failure_reasons={})

        self.model.hook = lambda: self.assertEqual(len(calls), 1)
        with patch.object(parent_search, "evaluate_sizes", side_effect=evaluate):
            result = runner.refine(self.problem, self.initial, GuidedSearchBudget(max_fast_scores=32,
                    max_geometry_calls=3, max_sizing_evaluations=3, max_seconds=20.))
        self.assertEqual(self.model.calls, 1)
        self.assertLessEqual(self.model.rows, 8)
        self.assertEqual(calls[0], 0)
        self.assertTrue(all(n == 32 for n in calls[1:]))
        self.assertTrue(check_layout(self.problem, result.layout).is_feasible)
        self.assertEqual(result.diagnostics["quality_prediction_stage"], "shortlist_only")

    def test_best_raw_candidate_keeps_first_slot_and_scores_are_unchanged(self):
        env = CalibratedEnvironment(self.problem, self.initial.layout, 2., Reference())
        env.set_baseline(self.initial.layout)
        env.candidates(env.root, 32, 8, 1024, 64, np.random.default_rng(2), lambda: False)
        runner = GuidedTopologyRefiner(Policy(seed=3), Reference(), self.model)
        nodes = [n for n in env.cache.values() if n is not env.root]
        best = min(nodes, key=lambda n: n.raw_cost)
        chosen = runner._shortlist(env, 6)
        self.assertEqual(chosen[0].raw_cost, best.raw_cost)
        self.assertLessEqual(self.model.rows, 24)
        self.assertTrue(all(n.snapshot.cost == n.raw_cost for n in env.cache.values()))

    def test_zero_budget_never_predicts(self):
        runner = GuidedTopologyRefiner(Policy(seed=3), Reference(), self.model)
        result = runner.refine(self.problem, self.initial, GuidedSearchBudget(max_seconds=0.))
        self.assertEqual(self.model.calls, 0)
        np.testing.assert_array_equal(result.layout, self.initial.layout)

    def test_frontier_prediction_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            GuidedSearchConfig(use_prediction=True)
