import unittest

import numpy as np
import torch

from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.ml.layout_refinement.search import InitialPlacement
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import (
    CalibratedObjective,
)
from project.ml.layout_refinement.experiments.versions.v048_operator_q.moves import warmup
from project.ml.layout_refinement.experiments.versions.v048_operator_q.policy import OperatorPolicy
from project.ml.layout_refinement.experiments.versions.v048_operator_q.rewards import log_cost
from project.ml.layout_refinement.experiments.versions.v048_operator_q.search import (
    FEATURE_NAMES, OPERATORS, GeometrySearch, OperatorConfig, OperatorRefiner,
)


class FlatReferences:
    def predict(self, _):
        return np.zeros((1, 2))


class OperatorSearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warmup()

    def setUp(self):
        self.layout = np.array([
            [0., 0., 2., 2.],
            [3., 0., 1., 1.],
            [5., 4., 1., 1.],
            [2., 3., 2., 1.],
            [4., 3., 1., 2.],
            [1., 5., 1., 1.],
        ])
        flags = np.array([
            [0, 1, 0, 0, 0],
            [1, 0, 0, 1, 0],
            [0, 0, 0, 1, 8],
            [0, 0, 7, 0, 0],
            [0, 0, 7, 0, 0],
            [0, 0, 0, 0, 0],
        ])
        self.problem = ProblemInput(6, self.layout[:, 2:].prod(axis=1),
                                    [[2, 0, 3.], [4, 0, 1.], [3, 4, 2.]],
                                    [[0, 2, 2.], [0, 5, 1.]], [[2., .25]],
                                    flags, self.layout)
        self.objective = CalibratedObjective(self.problem, FlatReferences())

    def test_compiled_metrics_match_geometry(self):
        env = GeometrySearch(self.problem, self.objective, OperatorConfig())
        for point in ([5., 4.], [4., 1.], [4., 0.]):
            layout = self.layout.copy()
            layout[2, :2] = point
            state = env.start(layout)
            _, soft, metrics = self.objective.measure(layout)
            self.assertAlmostEqual(state.metrics.wire, metrics["wire"])
            self.assertAlmostEqual(state.metrics.area, metrics["bbox_area"])
            self.assertEqual(state.metrics.boundary_misses.sum(), soft.boundary_violations)
            self.assertEqual(state.metrics.grouping, soft.grouping_violations)
            self.assertEqual(state.mib, soft.mib_violations)

    def test_branches_preserve_hard_constraints_and_parent(self):
        env = GeometrySearch(self.problem, self.objective, OperatorConfig(root_lp=0))
        state = env.start(self.layout)
        observation = env.observe(state)
        self.assertEqual(len(observation.features), len(FEATURE_NAMES))
        self.assertTrue(observation.mask.all())
        for action in range(len(OPERATORS)):
            with self.subTest(action=OPERATORS[action]):
                successor, reward, trials, scored = env.transition(state, observation, action)
                self.assertTrue(check_layout(self.problem, successor.layout).is_feasible)
                np.testing.assert_array_equal(successor.layout[0], self.layout[0])
                np.testing.assert_array_equal(successor.layout[1, 2:], self.layout[1, 2:])
                np.testing.assert_array_equal(state.layout, self.layout)
                self.assertEqual(state.step, 0)
                self.assertEqual(successor.step, 1)
                self.assertLessEqual(successor.energy, state.energy)
                self.assertGreaterEqual(reward, 0.)
                self.assertLessEqual(scored, trials)
        repaired, _, _, _ = env.transition(state, observation, OPERATORS.index("boundary"))
        self.assertFalse(repaired.metrics.boundary_misses[2])

    def test_exact_trial_cap_and_zero_budget(self):
        refiner = OperatorRefiner(FlatReferences())
        initial = InitialPlacement(self.layout)
        out = refiner.refine(self.problem, initial,
                             OperatorConfig(calls=36, trial_budget=19, root_lp=0), control="cycle")
        self.assertEqual(out.diagnostics["trials"], 19)
        self.assertEqual(out.diagnostics["stop"], "trials")
        self.assertTrue(check_layout(self.problem, out.layout).is_feasible)
        zero = refiner.refine(self.problem, initial, OperatorConfig(trial_budget=0))
        self.assertEqual(zero.diagnostics["trials"], 0)
        self.assertEqual(zero.diagnostics["lp_calls"], 0)
        np.testing.assert_array_equal(zero.layout, self.layout)

    def test_policy_respects_operator_mask(self):
        policy = OperatorPolicy()
        with torch.no_grad():
            for parameter in policy.parameters():
                parameter.zero_()
            policy.net[-1].bias[:] = torch.arange(len(OPERATORS))
        features = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        self.assertEqual(policy.choose(features, [True, False, True, False, False, False]), 2)

    def test_reward_relabel_uses_reference_gaps_and_real_soft_counts(self):
        search = GeometrySearch(self.problem, self.objective, OperatorConfig())
        state = search.start(self.layout)
        features = search.observe(state).features[None, :]
        estimates = np.array([self.objective.wire_reference, self.objective.area_reference])
        targets = np.array([state.metrics.wire * .75, state.metrics.area * 2.])
        expected = CalibratedObjective(self.problem, references=targets).measure(self.layout)[0]
        self.assertAlmostEqual(float(np.exp(log_cost(features, estimates, targets)[0])),
                               expected, places=6)


if __name__ == "__main__":
    unittest.main()
