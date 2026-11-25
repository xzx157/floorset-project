import unittest

import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.ml.layout_refinement.search import InitialPlacement
from project.ml.layout_refinement.experiments.versions.v048_operator_q.moves import warmup
from project.ml.layout_refinement.experiments.versions.v050_residual_contacts.search import (
    ContactConfig, ContactRefiner, free_intervals,
)


class FlatReferences:
    def predict(self, _):
        return np.zeros((1, 2))


class ContactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warmup()

    def test_free_intervals_keep_exact_contact_endpoints(self):
        spans = free_intervals(0., 6., np.array([3., 1., 4.]), np.array([4., 2., 5.]))
        self.assertEqual(list(spans), [(0., 1.), (2., 3.), (4., 4.), (5., 6.)])

    def test_reinsertion_repairs_a_corner_by_displacing_blocker(self):
        layout = np.array([[0., 0., 1., 1.], [1., 0., 1., 1.],
                           [0., 1., 1., 1.], [1., 1., 1., 1.]])
        flags = [[0, 1, 0, 0, 0], [0, 1, 0, 0, 0],
                 [1, 0, 0, 0, 0], [1, 0, 0, 0, 5]]
        problem = ProblemInput(4, np.ones(4), [], [], [], flags, layout)
        config = ContactConfig(moves=1, max_seconds=1.)
        result = ContactRefiner(FlatReferences()).refine(problem, InitialPlacement(layout), config)
        self.assertTrue(check_layout(problem, result.layout).is_feasible)
        np.testing.assert_array_equal(result.layout[:2], layout[:2])
        np.testing.assert_array_equal(result.layout[3], layout[2])
        self.assertEqual(result.diagnostics["best"][2], 0)
        self.assertGreater(result.diagnostics["passes"][0]["ejection_trials"], 0)

    def test_positive_length_contact_joins_group(self):
        layout = np.array([[0., 0., 1., 1.], [1.05, .2, 1., 1.], [2.2, 0., 1., 1.]])
        flags = [[0, 1, 0, 4, 0], [1, 0, 0, 4, 0], [0, 1, 0, 0, 0]]
        problem = ProblemInput(3, np.ones(3), [], [], [], flags, layout)
        result = ContactRefiner(FlatReferences()).refine(
            problem, InitialPlacement(layout), ContactConfig(moves=1, max_seconds=1.))
        self.assertTrue(check_layout(problem, result.layout).is_feasible)
        self.assertEqual(result.diagnostics["best"][2], 0)
        self.assertEqual(result.diagnostics["passes"][0]["ejection_trials"], 0)
        np.testing.assert_array_equal(result.layout[[0, 2]], layout[[0, 2]])


if __name__ == "__main__":
    unittest.main()
