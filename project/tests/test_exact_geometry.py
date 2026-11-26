import math
import unittest

import numpy as np

from project.ml.initial_placement.experiments.versions.v020_refined_reference.kernels import LayoutQuality
from project.ml.initial_placement.experiments.versions.v020_refined_reference.polish import primitives
from project.ml.initial_placement.experiments.versions.v048_exact_geometry.geometry import _optimize, refine
from project.ml.initial_placement.experiments.versions.v048_exact_geometry.sweep import sweep
from project.ml.layout_refinement.geometry import ProblemInput, check_layout


def quality(problem):
    return LayoutQuality(problem.area_targets, problem.constraints, problem.b2b_connectivity,
                         problem.p2b_connectivity, problem.pins_pos)


class ExactGeometryTests(unittest.TestCase):
    def test_joint_step_reduces_wire_with_duplicate_nets_and_fixed_block(self):
        layout = np.array([[0., 0., 1., 1.], [1.1, .2, 1., 1.], [2.2, .25, 1., 1.]])
        flags = np.zeros((3, 5), dtype=int)
        flags[0, [0, 1, 4]] = [1, 1, 9]
        problem = ProblemInput(3, np.ones(3), [[0, 1, 1.], [1, 0, 2.], [1, 2, 1.]],
                               [[0, 2, 1.], [1, 2, 1.]], [[0., 0.], [0., 0.]], flags, layout)
        objective = quality(problem)
        choices, status = _optimize(problem, layout, objective, (1., 50.), alternate=False, deadline=math.inf)
        self.assertIn(status, ("Solved", "AlmostSolved"))
        self.assertTrue(choices)
        for candidate in choices:
            self.assertTrue(check_layout(problem, candidate).is_feasible)
            np.testing.assert_array_equal(candidate[0], layout[0])
            self.assertLess(objective.wire(candidate), objective.wire(layout) - .01)

    def test_axis_sweep_keeps_a_touching_group_and_anchor(self):
        layout = np.array([[0., 0., 1., 1.], [1., 1., 1., 1.], [2., 1., 1., 1.], [3., 3., 1., 1.]])
        flags = np.zeros((4, 5), dtype=int)
        flags[0, [0, 1, 4]] = [1, 1, 9]
        flags[3, :2] = 1
        flags[1:3, 3] = 1
        problem = ProblemInput(4, np.ones(4), [], [[0, 1, 2.], [0, 2, 1.]], [[0., 1.5]], flags, layout)
        objective = quality(problem)
        candidate = sweep(problem, layout, objective)
        self.assertTrue(check_layout(problem, candidate).is_feasible)
        np.testing.assert_array_equal(candidate[[0, 3]], layout[[0, 3]])
        before, after = primitives(layout, objective), primitives(candidate, objective)
        self.assertEqual(after[2], 0)
        self.assertLessEqual(after[1], before[1])
        self.assertLess(after[0], before[0])

    def test_pipeline_accepts_serialized_neural_rectangles(self):
        layout = np.array([[0., 0., 1., 1.], [1.1, .2, 1., 1.]])
        problem = ProblemInput(2, np.ones(2), [[0, 1, 1.]], [], [], np.zeros((2, 5)))
        candidate, _ = refine(problem, layout, layout.tolist())
        self.assertTrue(check_layout(problem, candidate).is_feasible)
