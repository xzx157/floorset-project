import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from project.ml.layout_refinement.geometry import InputObjective, ProblemInput, check_layout
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import synthetic_case
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.environment import (
    TopologyEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ppo import Policy
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import (
    SearchBudget, SearchConfig,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.sizing import (
    evaluate_sizes as greedy_sizes,
)
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing import search, sizing


class AnnealedSizingTests(unittest.TestCase):
    def setUp(self):
        self.problem, self.initial = synthetic_case(21, 19021)
        self.env = TopologyEnvironment(self.problem, self.initial.layout, 2.)
        self.config = SearchConfig(steps_per_episode=3, patience=0)
        self.annealing = sizing.AnnealingConfig(proposals=64, lp_trials=12)

    def greedy(self):
        return greedy_sizes(self.env, self.env.initial, self.config, 12, time.perf_counter() + 20., 1., 0)

    def anneal(self, calls=12, seconds=20.):
        return sizing.evaluate_sizes(self.env, self.env.initial, self.config, self.annealing,
                                     calls, time.perf_counter() + seconds, 1., 0)

    def test_visits_all_units_and_keeps_sizes_and_mib_legal(self):
        original = self.env.sizes.copy()
        decoder = self.env.initial.decoder
        native = decoder.decode
        tried = []

        def decode(sizes, reference):
            tried.append(sizes.copy())
            return native(sizes, reference)

        before = self.greedy()
        with patch.object(decoder, "decode", side_effect=decode):
            after = self.anneal()
        self.assertEqual(after.visited_units, after.units)
        self.assertGreater(after.visited_units, 2)
        self.assertGreater(after.uphill_moves, 0)
        self.assertEqual(after.trials, before.trials + self.annealing.proposals)
        self.assertLessEqual(after.lp_calls, self.annealing.lp_trials)
        self.assertLessEqual(after.cost, before.cost)
        self.assertTrue(check_layout(self.problem, after.layout).is_feasible)
        for sizes in tried:
            np.testing.assert_allclose(sizes.prod(axis=1), self.problem.area_targets)
            np.testing.assert_array_equal(sizes[[0, -1]], original[[0, -1]])
            np.testing.assert_array_equal(sizes[3], sizes[4])
        np.testing.assert_array_equal(self.env.sizes, original)

    def test_greedy_layout_survives_failed_finalist_lps(self):
        before = self.greedy()
        failed = SimpleNamespace(status="timeout", diagnostics={"lp_calls": 1})
        with patch.object(sizing, "optimize_geometry", return_value=failed):
            after = self.anneal()
        self.assertGreater(after.failure_reasons["timeout"], 0)
        self.assertAlmostEqual(after.cost, before.cost)
        np.testing.assert_array_equal(after.layout, before.layout)

    def test_deadline_and_global_call_limit(self):
        after = self.anneal(calls=1)
        self.assertEqual((after.calls, after.scored_proposals), (1, 0))
        self.assertIsNotNone(after.layout)
        expired = self.anneal(seconds=0.)
        self.assertEqual((expired.calls, expired.trials), (0, 0))

    def test_vectorized_screening_matches_existing_proxy_with_group_contacts(self):
        p = self.problem
        flags = p.constraints.copy()
        flags[:, 3] = 3
        flags[-6:, 3] = 5
        p = ProblemInput(p.block_count, p.area_targets, p.b2b_connectivity, p.p2b_connectivity,
                         p.pins_pos, flags, p.target_positions)
        objective = InputObjective(p)
        fast = sizing.ScreeningObjective(objective)
        layout = self.initial.layout.copy()
        self.assertAlmostEqual(fast.measure(layout), objective.measure(layout)[0], places=12)
        layout[:, 0] = np.cumsum(layout[:, 2]) - layout[:, 2]
        layout[:, 1] = 0
        self.assertAlmostEqual(fast.measure(layout), objective.measure(layout)[0], places=12)
        layout[4:, 0] += 2
        layout[7:, 1] += 1
        self.assertAlmostEqual(fast.measure(layout), objective.measure(layout)[0], places=12)

    def test_training_and_inference_score_same_topology_at_shared_steps(self):
        runner = search.AnnealedTopologyRefiner(Policy(11), self.config, annealing=self.annealing)
        budget = SearchBudget(max_steps=6, max_episodes=2, max_seconds=30., seed=31)
        scored = []
        native = sizing.evaluate_sizes

        def evaluate(env, state, *args):
            result = native(env, state, *args)
            scored.append((state.topology.to_lists(), state.raw.copy(), args[-1], result.cost))
            return result

        with patch.object(search, "evaluate_sizes", side_effect=evaluate):
            trained, path, _ = runner.collect(self.problem, self.initial, budget)
            dense = list(scored)
            scored.clear()
            inferred = runner.refine(self.problem, self.initial, budget)
        self.assertEqual((trained.steps, inferred.steps, len(path)), (6, 6, 6))
        self.assertEqual((trained.evaluations, inferred.evaluations), (7, 3))
        for i, (topology, raw, seed, cost) in zip((0, 3, 6), scored):
            self.assertEqual((topology, seed, cost), (dense[i][0], dense[i][2], dense[i][3]))
            np.testing.assert_array_equal(raw, dense[i][1])
            np.testing.assert_array_equal(raw[:, 2:], self.initial.layout[:, 2:])
        np.testing.assert_allclose([step.reward for step in path], -np.diff([row[3] for row in dense]))
        np.testing.assert_array_equal(trained.layout, inferred.layout)


if __name__ == "__main__":
    unittest.main()
