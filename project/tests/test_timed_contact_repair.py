import unittest
from unittest.mock import patch

import numpy as np

from project.ml.initial_placement.experiments.versions.v049_timed_contact_repair import repair
from project.ml.layout_refinement.geometry import ProblemInput, check_layout, evaluate_soft_constraints


class TimedContactRepairTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repair.warmup()

    def run_repair(self, layout, flags, edges):
        problem = ProblemInput(len(layout), layout[:, 2:].prod(axis=1), edges, [], [], flags, layout)
        self.assertTrue(check_layout(problem, layout).is_feasible)
        with patch.object(repair, "MAX_SECONDS", 1.):
            result, work = repair.repair(problem, layout, prior_seconds=100.)
        self.assertTrue(check_layout(problem, result).is_feasible)
        self.assertGreater(work["moves"], 0)
        self.assertLessEqual(work["timed_bound"], 1.)
        fixed = flags[:, 1] > 0
        np.testing.assert_array_equal(result[fixed], layout[fixed])
        self.assertEqual(evaluate_soft_constraints(problem, result).total_soft_violations, 0)
        return result

    def test_joint_push_closes_gap_around_two_anchored_blockers(self):
        # Each rectangle can close only part of the gap on its own.
        layout = np.array([[.5, 0., 1., 1.], [2.5, .75, 1., 1.],
                           [2.125, 0., .25, .5], [1.75, 1.25, .25, .5]])
        flags = np.zeros((4, 5), dtype=int)
        flags[2:, 1] = 1
        flags[:2, 3] = 1
        result = self.run_repair(layout, flags, [[0, 1, 1.]])
        self.assertGreater(result[0, 0], layout[0, 0])
        self.assertLess(result[1, 0], layout[1, 0])
        self.assertEqual(result[0, 0] + result[0, 2], result[1, 0])

    def test_group_bridge_can_resolve_diagonal_separation(self):
        layout = np.array([[0., 0., 1., 1.], [1.25, 1.25, 1., 1.]])
        flags = np.zeros((2, 5), dtype=int)
        flags[0, 1] = 1
        flags[:, 3] = 1
        self.run_repair(layout, flags, [[0, 1, 1.]])

    def test_boundary_push_can_move_outline_to_preplaced_block(self):
        layout = np.array([[0., 0., 1., 1.], [1.5, 1.25, 1., 1.]])
        flags = np.zeros((2, 5), dtype=int)
        flags[0, 1] = 1
        flags[:, 4] = 4
        result = self.run_repair(layout, flags, [[0, 1, 1.]])
        self.assertEqual(result[1, 1], 0.)
