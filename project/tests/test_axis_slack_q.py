import unittest

import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.ml.layout_refinement.search import InitialPlacement
from project.ml.layout_refinement.experiments.versions.v048_operator_q.moves import warmup
from project.ml.layout_refinement.experiments.versions.v049_axis_slack_q.policy import AxisPolicy
from project.ml.layout_refinement.experiments.versions.v049_axis_slack_q.search import (
    ACTIONS, FEATURES, AxisConfig, AxisRefiner,
)


class AxisRefinementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warmup()

    def test_joint_width_and_position_preserve_connections_and_hard_geometry(self):
        layout = np.array([[0., 0., 1., 1.], [4., 0., 1., 1.],
                           [4., 1., 1., 1.], [0., 2., 1., 1.]])
        flags = [[0, 1, 0, 0, 0], [0, 0, 7, 2, 2], [0, 0, 7, 2, 0], [1, 0, 0, 0, 0]]
        problem = ProblemInput(4, np.ones(4), [[0, 1, 4.], [0, 2, 1.]],
                               [], [], flags, layout)
        config = AxisConfig(calls=1, max_seconds=1., per_lp_seconds=.5)
        output = AxisRefiner(None).refine(problem, InitialPlacement(layout), config,
                                          references=np.array([5., 10.]))
        self.assertTrue(check_layout(problem, output.layout).is_feasible)
        np.testing.assert_array_equal(output.layout[0], layout[0])
        np.testing.assert_array_equal(output.layout[3, 2:], layout[3, 2:])
        np.testing.assert_array_equal(output.layout[1, 2:], output.layout[2, 2:])
        np.testing.assert_array_equal(output.layout[:, [1, 3]], layout[:, [1, 3]])
        self.assertLess(output.layout[1, 2], layout[1, 2])
        initial_wire, initial_area, initial_soft = output.diagnostics["initial"]
        wire, area, soft = output.diagnostics["best"]
        self.assertLess(wire, initial_wire)
        self.assertLess(area, initial_area)
        self.assertEqual(soft, initial_soft)
        self.assertEqual(output.diagnostics["actions"], [{"name": "x_wire", "status": "accepted"}])

    def test_boundary_repair_has_priority_and_is_scored(self):
        layout = np.array([[0., 0., 1., 1.], [2., 1., 1., 1.], [4., 0., 1., 1.]])
        flags = [[0, 1, 0, 0, 0], [0, 0, 0, 0, 1], [0, 1, 0, 0, 0]]
        problem = ProblemInput(3, np.ones(3), [[0, 1, 2.]], [], [], flags, layout)
        config = AxisConfig(calls=1, max_seconds=1., per_lp_seconds=.5)
        output = AxisRefiner(None).refine(problem, InitialPlacement(layout), config,
                                          references=np.array([3., 7.]))
        self.assertTrue(check_layout(problem, output.layout).is_feasible)
        self.assertAlmostEqual(output.layout[1, 0], 0.)
        self.assertEqual(output.diagnostics["best"][2], 0)
        self.assertEqual(output.diagnostics["actions"], [{"name": "x_repair", "status": "accepted"}])

    def test_axis_policy_uses_matching_feature_order_and_respects_mask(self):
        features = np.arange(len(FEATURES), dtype=float)
        encoded = AxisPolicy.encode(np.stack([features, features]), np.array([0, 1]))
        np.testing.assert_array_equal(encoded[:, 3], [3., -3.])
        np.testing.assert_array_equal(encoded[1, 10:15], features[15:20])
        np.testing.assert_array_equal(encoded[1, 20:23], features[[21, 23, 25]])
        policy = AxisPolicy(np.zeros(len(FEATURES)), np.ones(len(FEATURES)),
                            np.zeros((3, len(FEATURES) + 1)))
        policy.coefficients[:, 0] = [4., 2., 5.]
        mask = [False, True, True, True, False, False]
        self.assertEqual(ACTIONS[policy.choose(features, mask)], "y_wire")


if __name__ == "__main__":
    unittest.main()
