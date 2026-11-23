"""Objective equivalence, broad proposals, deferred LPs and safe graph search."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from project.ml.layout_refinement.geometry import InputObjective, ProblemInput, check_layout
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import synthetic_case
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import Decoder
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import SearchBudget, SearchConfig
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import AnnealingConfig
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.environment import TopologyEnvironment
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.inference import SoftObservationRefiner
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import Policy
from project.ml.layout_refinement.experiments.versions.v011_guided_topology.environment import GuidedEnvironment
from project.ml.layout_refinement.experiments.versions.v011_guided_topology.screening import FastScreen
from project.ml.layout_refinement.experiments.versions.v011_guided_topology import search
from project.ml.layout_refinement.experiments.versions.v011_guided_topology.search import (
    GuidedSearchBudget, GuidedSearchConfig, GuidedTopologyRefiner,
)


class ScreeningTests(unittest.TestCase):
    def test_fast_objective_and_all_observations_match_authoritative_versions(self):
        for n in (8, 21, 70):
            problem, initial = synthetic_case(n, 71)
            old = TopologyEnvironment(problem, initial.layout, 2.)
            fast = FastScreen(InputObjective(problem), old.sizes)
            snapshot = fast.measure(old.initial.raw, old.initial.topology.active_count, .375)
            self.assertAlmostEqual(snapshot.cost, old.objective.measure(old.initial.raw)[0], places=10)
            np.testing.assert_allclose(snapshot.features, old.features(old.initial, .375), atol=1e-12)
            changed = initial.layout.copy()
            changed[1, 2] *= 1.01
            with self.assertRaisesRegex(ValueError, "fixed reference sizes"):
                fast.measure(changed, old.initial.topology.active_count)

    def test_no_soft_constraints_and_empty_connections(self):
        layout = np.array([[0., 0., 1., 1.], [2., 0., 2., 1.]])
        problem = ProblemInput.from_solve(2, [1., 2.], [], [], [], np.zeros((2, 5)))
        objective = InputObjective(problem)
        snap = FastScreen(objective, layout[:, 2:]).measure(layout, 2)
        self.assertAlmostEqual(snap.cost, objective.measure(layout)[0])
        np.testing.assert_array_equal(snap.features[9:], 0.)

    def test_positive_mib_grouping_and_boundary_violations(self):
        layout = np.array([[0., 0., 1., 1.], [1., 0., 1., 1.],
                           [3., 0., 1., 2.], [5., 0., 2., 1.]])
        flags = np.zeros((4, 5), dtype=int)
        flags[0, 4], flags[1, 4] = 1, 2
        flags[:3, 3], flags[2:, 2] = 1, 1
        problem = ProblemInput.from_solve(4, [1., 1., 2., 2.], [], [], [], flags)
        objective = InputObjective(problem)
        snap = FastScreen(objective, layout[:, 2:]).measure(layout, 4)
        np.testing.assert_allclose(snap.features[9:], [.2, .2, .2, .6])
        self.assertAlmostEqual(snap.cost, objective.measure(layout)[0], places=12)


class ProposalTests(unittest.TestCase):
    def setUp(self):
        self.problem, self.initial = synthetic_case(21, 71)
        self.env = GuidedEnvironment(self.problem, self.initial.layout, 2.)

    def test_broad_menu_canonical_cache_and_feature_shape(self):
        env = self.env
        before = self.initial.layout.copy()
        candidates, actions = env.candidates(env.root, 32, 16, 2048, 64,
                                              np.random.default_rng(3), lambda: False)
        self.assertGreater(len(candidates), 8)
        features = env.move_features(env.root, candidates, actions, 8)
        self.assertEqual(features.shape, (len(candidates), 36))
        for node in candidates:
            _, direct = Decoder(node.topology, self.problem).decode(env.sizes, env.reference_xy)
            np.testing.assert_array_equal(node.raw, direct)
            self.assertAlmostEqual(node.snapshot.cost, env.objective.measure(node.raw)[0], places=10)
        old = TopologyEnvironment(self.problem, self.initial.layout, 2.)
        np.testing.assert_allclose(features[0, :13], old.features(env.state(env.root), 0.), atol=1e-12)
        first_count = len(env.cache)
        env.candidates(env.root, 32, 16, 4096, 128, np.random.default_rng(3), lambda: False)
        self.assertGreater(env.counts["duplicates"], 0)
        self.assertEqual(env.counts["fast_scores"] + 1, len(env.cache))
        self.assertGreaterEqual(len(env.cache), first_count)
        np.testing.assert_array_equal(self.initial.layout, before)

    def test_guided_proposals_include_far_swaps_and_protect_anchors(self):
        actions = list(self.env._ordered_actions(self.env.root, 32, np.random.default_rng(9)))
        guided = [a for a, source in actions if source == "guided_swap"]
        self.assertTrue(any(abs(i - j) > 1 for _, i, j in guided))
        for _, i, j in guided:
            for index in (i, j):
                block = self.env.root.topology.order[index]
                self.assertEqual(self.problem.constraints[block, 1], 0)


class SearchTests(unittest.TestCase):
    search_module = search
    def setUp(self):
        self.problem, self.initial = synthetic_case(21, 71)
        self.policy = Policy(19)
        self.source_config = SearchConfig(size_trials=1)
        self.annealing = AnnealingConfig(proposals=8, lp_trials=3)
        self.config = GuidedSearchConfig(candidate_pool=32, finalists=2)
        self.budget = GuidedSearchBudget(max_fast_scores=64, max_expansions=4, max_sizing_evaluations=3,
                                         max_geometry_calls=30, max_seconds=8, seed=29)

    def runner(self, config=None):
        return GuidedTopologyRefiner(self.policy, self.config if config is None else config,
                                     geometry_config=self.source_config, annealing=self.annealing)

    def test_many_fast_scores_then_final_sizing_without_using_critic(self):
        original = self.search_module.evaluate_sizes
        sizing_calls, actor_calls = [], []
        distribution = self.policy.distribution

        def geometry(env, *args, **kwargs):
            sizing_calls.append(env.counts["fast_scores"])
            return original(env, *args, **kwargs)

        def actor(moves):
            actor_calls.append(len(sizing_calls))
            return distribution(moves)

        with patch.object(self.search_module, "evaluate_sizes", side_effect=geometry), \
                patch.object(self.policy, "distribution", side_effect=actor), \
                patch.object(self.policy, "value", side_effect=AssertionError("critic is not a cost score")):
            result = self.runner().refine(self.problem, self.initial, self.budget)
        self.assertEqual(result.fast_scores, 64)
        self.assertEqual(result.unique_topologies, 65)
        self.assertEqual(sizing_calls[0], 0)
        self.assertTrue(all(x == 64 for x in sizing_calls[1:]))
        self.assertTrue(actor_calls and all(x == 1 for x in actor_calls))
        self.assertLessEqual(result.sizing_evaluations, 3)
        self.assertLessEqual(result.geometry_calls, 30)
        self.assertTrue(check_layout(self.problem, result.layout).is_feasible)
        self.assertLessEqual(result.best_cost, result.initial_cost)
        self.assertEqual(result.schema_version, 4)

    def test_fixed_only_preserves_original_initial_sizing(self):
        result = self.runner().refine(self.problem, self.initial, replace(self.budget, max_sizing_evaluations=1))
        old = SoftObservationRefiner(self.policy, self.source_config, annealing=self.annealing).refine(
            self.problem, self.initial, SearchBudget(max_steps=0, max_seconds=8, seed=29))
        self.assertEqual(result.fast_scores, 0)
        self.assertEqual(result.sizing_evaluations, 1)
        self.assertAlmostEqual(result.best_cost, old.best_cost, places=10)
        np.testing.assert_allclose(result.layout, old.layout, atol=1e-9)

    def test_small_expansion_and_trial_budgets_and_disabled_prior(self):
        with patch.object(self.policy, "distribution", side_effect=AssertionError("prior disabled")):
            result = self.runner(replace(self.config, use_policy=False)).refine(
                self.problem, self.initial, replace(self.budget, max_topology_trials=12, max_expansions=1))
        self.assertLessEqual(result.topology_trials, 12)
        self.assertLessEqual(result.fast_scores, 12)
        self.assertLessEqual(result.expansions, 1)
        self.assertFalse(result.diagnostics["actor_used"])

    def test_zero_budget_returns_independent_initial(self):
        for field in ("max_seconds", "max_sizing_evaluations", "max_geometry_calls", "geometry_max_seconds"):
            with patch.object(self.search_module, "evaluate_sizes", side_effect=AssertionError("zero budget")):
                result = self.runner().refine(self.problem, self.initial, replace(self.budget, **{field: 0}))
            np.testing.assert_array_equal(result.layout, self.initial.layout)
            self.assertFalse(np.shares_memory(result.layout, self.initial.layout))
            self.assertEqual(result.stop_reason, "zero_budget")

    def test_invalid_sizing_result_never_replaces_legal_fallback(self):
        bad = self.initial.layout.copy()
        bad[:, 0] = -1.
        outcome = SimpleNamespace(layout=bad, cost=0., calls=1, lp_calls=1, trials=1, failure_reasons={})
        with patch.object(self.search_module, "evaluate_sizes", return_value=outcome):
            result = self.runner().refine(self.problem, self.initial, self.budget)
        np.testing.assert_array_equal(result.layout, self.initial.layout)
        self.assertEqual(result.best_cost, result.initial_cost)
        self.assertTrue(all(not row["feasible"] for row in result.diagnostics["sizing_passes"]))

    def test_invalid_initial_rejected_and_config_validated(self):
        bad = self.initial.layout.copy()
        bad[0, 0] = -1.
        with self.assertRaisesRegex(ValueError, "hard-legal"):
            self.runner().refine(self.problem, {"layout": bad}, self.budget)
        for kwargs in ({"candidate_pool": 0}, {"search_fraction": 1.}, {"policy_children": 99}):
            with self.assertRaises(ValueError):
                GuidedSearchConfig(**kwargs)
        for kwargs in ({"max_fast_scores": -1}, {"seed": True}, {"max_seconds": float("nan")}):
            with self.assertRaises(ValueError):
                GuidedSearchBudget(**kwargs)


if __name__ == "__main__":
    unittest.main()
