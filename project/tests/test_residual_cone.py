"""Residual cone eligibility and per-category rollback."""

import unittest
from unittest.mock import patch

import numpy as np

from project.ml.initial_placement.experiments.versions.v051_residual_cone import geometry
from project.ml.layout_refinement.geometry import ProblemInput


class ResidualConeTests(unittest.TestCase):
    def setUp(self):
        self.layout = np.array([[0., 0., 2., 1.], [3., 1., 1., 1.], [2., 2., 1., 1.]])
        flags = np.zeros((3, 5))
        flags[:2, 3] = 1
        flags[0, [1, 4]] = 1
        flags[1, 4] = 8
        self.problem = ProblemInput(3, [2., 1., 1.], [[0, 1, 1.]], [], [], flags, self.layout)

    def test_zero_residual_hint_skips_cone(self):
        with patch.object(geometry, "_optimize") as optimize:
            out, info = geometry.refine(self.problem, self.layout, self.layout, 1., hint=(0, 0, 1))
        optimize.assert_not_called()
        self.assertIs(out, self.layout)
        self.assertFalse(info["attempted"])

    def test_serialized_neural_rectangles_support_residual_solve(self):
        improved = self.layout.copy()
        improved[1, :2] = [2., 0.]
        with patch.object(geometry, "_optimize", return_value=((improved,), "Solved")):
            out, info = geometry.refine(self.problem, self.layout, self.layout.tolist(), 2.)
        self.assertIs(out, improved)
        self.assertTrue(info["accepted"])
        self.assertEqual(info["soft_before"], (1, 1, 0))
        self.assertEqual(info["soft_after"], (0, 0, 0))

    def test_other_category_cannot_increase(self):
        layout = np.vstack((self.layout, [4., 0., 1., 1.]))
        layout[:, 0] += 1.
        target = np.vstack((self.problem.target_positions, [-1.] * 4))
        target[0] = layout[0]
        flags = np.vstack((self.problem.constraints, [0, 0, 0, 1, 0]))
        p = ProblemInput(4, [2., 1., 1., 1.], [[0, 1, 1.]], [], [], flags, target)
        trades = layout.copy()
        trades[1, :2] = [3., .5]
        trades[2, 0] = 0.
        trades[3, :2] = [4., .5]
        with patch.object(geometry, "_optimize", return_value=((trades,), "Solved")):
            out, info = geometry.refine(p, layout, layout, 2.)
        self.assertIs(out, layout)
        self.assertFalse(info["accepted"])
        self.assertEqual(info["soft_after"], (1, 2, 0))


if __name__ == "__main__":
    unittest.main()
