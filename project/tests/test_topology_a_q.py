from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import (
    CalibratedObjective,
)
from project.ml.layout_refinement.experiments.versions.v055_topology_a_q import search
from project.ml.layout_refinement.experiments.versions.v055_topology_a_q.policy import DispatchPolicy, fit


class TopologyAQTest(unittest.TestCase):
    def setUp(self):
        self.layout = np.array([[0., 0., 1., 1.], [2., 0., 1., 1.],
                               [0., 2., 1., 1.], [2., 2., 1., 1.]])
        self.problem = ProblemInput(
            4, np.ones(4), [[0, 1, 2.], [0, 2, 1.], [1, 3, 1.]],
            [], [], np.zeros((4, 5)), None,
        )
        self.objective = CalibratedObjective(self.problem, references=(3., 4.))

    def test_expansion_keeps_the_same_root_and_enforces_work_caps(self):
        budget = search.SearchBudget(expansions=1, candidates_per_expansion=4,
                                     trials_per_expansion=16)
        session = search.TopologySearch(self.problem, self.layout, self.objective, budget, seed=3)
        state = session.initial
        first = session.observe(state)
        self.assertEqual(first.mask.tolist(), [True, False, False])
        successor = session.expand(state, first, 0)
        self.assertEqual(len(state.environment.cache), 1)
        self.assertEqual(state.environment.counts["fast_scores"], 0)
        self.assertEqual(successor.actions, (0,))
        self.assertLessEqual(successor.environment.counts["fast_scores"], 4)
        self.assertGreater(successor.environment.counts["fast_scores"], 0)
        self.assertLessEqual(successor.environment.counts["topology_trials"], 16)
        self.assertFalse(session.observe(successor).mask.any())
        self.assertTrue(all(check_layout(self.problem, x).is_feasible for x in session.finalists(successor)))

    def test_final_selection_keeps_a_valid_root_and_reuses_exact_evaluations(self):
        compact = self.layout.copy()
        compact[:, :2] /= 2
        worse = self.layout.copy()
        worse[:, :2] *= 2
        with patch.object(search, "geometry_a", side_effect=lambda problem, raw, *_a, **_kw:
                          SimpleNamespace(layout=raw)) as solve:
            geometry = search.GeometrySelection(self.problem, self.layout, self.layout,
                                                self.objective, search.SearchBudget())
            self.assertIs(geometry.choose([worse]).winner, geometry.root)
            selected = geometry.choose([worse, compact])
            self.assertIs(selected.winner, geometry.choose([compact]).winner)
        self.assertEqual(solve.call_count, 3)
        self.assertLessEqual(selected.ratio, 1.)
        np.testing.assert_array_equal(selected.winner.layout, compact)

    def test_encoding_failure_uses_root_without_calling_policy(self):
        class Reference:
            def predict(self, _):
                return np.zeros((1, 2))

        with (
            patch.object(search, "CalibratedEnvironment", side_effect=search.Incompatible("anchor")),
            patch.object(search, "geometry_a", return_value=SimpleNamespace(layout=self.layout)),
        ):
            output = search.refine(self.problem, self.layout, self.layout, Reference(), policy=None)
        self.assertEqual(output.diagnostics["encoding_error"], "anchor")
        self.assertEqual(output.diagnostics["a_calls"], 1)
        np.testing.assert_array_equal(output.layout, self.layout)

    def test_multistep_targets_and_inference_mask(self):
        width, actions = len(search.FEATURES), len(search.ACTIONS)
        present = np.zeros((2, width))
        following = np.zeros((2, actions, width))
        mask = np.array([[False, True, False], [False, False, False]])
        batch = present, np.array([0, 1]), np.array([0., 1.]), following, mask
        policy, myopic, trace = fit(batch, iterations=3, discount=.8)
        self.assertEqual(len(trace), 3)
        self.assertFalse(np.array_equal(myopic.weights, policy.weights))
        model = DispatchPolicy(np.zeros(width), np.ones(width), np.r_[np.zeros(width + 1), 1., 2., 3.],
                               np.ones(actions, dtype=bool))
        self.assertEqual(model.choose(following[0], np.array([True, True, False])), 1)
        self.assertFalse(policy.supported[2])
        self.assertEqual(policy.choose(following[0], np.array([True, False, True])), 0)


if __name__ == "__main__":
    unittest.main()
