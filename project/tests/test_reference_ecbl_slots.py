"""Regression fixtures for the micro-overlap codec and protected ECBL exchanges."""

import unittest

import numpy as np

from project.ml.initial_placement.experiments.versions.v050_ecbl_slot_search.search import SearchBudget, refine
from project.ml.initial_placement.experiments.versions.v050_ecbl_slot_search.slots import ReferenceSlots
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import Decoder, ECBL, Incompatible
from project.ml.layout_refinement.geometry import ProblemInput, check_layout


def problem_for(layout, flags):
    return ProblemInput(len(layout), layout[:, 2:].prod(axis=1), [], [], [], flags, layout)


class ReferenceSlotsTests(unittest.TestCase):
    def assert_embeds(self, layout):
        original = layout.copy()
        rooms = ReferenceSlots.from_layout(layout)
        np.testing.assert_array_equal(layout, original)
        self.assertTrue((rooms.lower[:len(layout)] <= layout[:, :2] + 1e-6).all())
        self.assertTrue((rooms.upper[:len(layout)] >= layout[:, :2] + layout[:, 2:] - 1e-6).all())

    def test_legal_micro_overlap_crossing_old_coordinate_bins(self):
        layout = np.array([[0., 0., 1., 1.], [1. - 2. ** -24, 0., 1., 1.],
                           [1. - 1.02e-6, 2., .5, 1.]])
        problem = problem_for(layout, np.zeros((3, 5)))
        self.assertTrue(check_layout(problem, layout).is_feasible)
        with self.assertRaisesRegex(Incompatible, "disjoint coordinate partition"):
            ECBL.from_layout(layout)
        self.assert_embeds(layout)

    def test_anchor_chain_exceeds_old_room_tolerance(self):
        gap = 2. ** -24
        layout = np.array([[0., 0., 1., 1.], [0., 1. - gap, 1., 1.], [0., 2. - 2. * gap, 1., 1.]])
        flags = np.zeros((3, 5))
        flags[2, 1] = 1
        problem = problem_for(layout, flags)
        self.assertTrue(check_layout(problem, layout).is_feasible)
        decoder = Decoder(ECBL.from_layout(layout), problem)
        with self.assertRaisesRegex(Incompatible, "displace a preplaced block"):
            decoder.decode(layout[:, 2:], layout[:, :2])
        self.assert_embeds(layout)

    def test_hard_overlap_is_not_hidden_in_the_guide(self):
        with self.assertRaises(Incompatible):
            ReferenceSlots.from_layout(np.array([[0., 0., 1., 1.], [.99, 0., 1., 1.]]))

    def test_vacancy_exchange_connects_a_group_without_moving_anchor(self):
        layout = np.array([[0., 0., 1., 1.], [3., 0., 1., 1.]])
        flags = np.zeros((2, 5))
        flags[0, 1] = 1
        flags[:, [2, 3]] = 1
        problem = problem_for(layout, flags)
        budget = SearchBudget(seconds=1., solve_fraction=1., perimeter=False)
        output, work = refine(problem, layout, 1., budget=budget)
        self.assertTrue(work["accepted"])
        self.assertEqual(work["action"][0], "swap_fb")
        self.assertEqual(work["soft_before"], (0, 1, 0))
        self.assertEqual(work["soft_after"], (0, 0, 0))
        self.assertTrue(check_layout(problem, output).is_feasible)
        np.testing.assert_array_equal(output[0], layout[0])
        np.testing.assert_array_equal(output[:, 2:], layout[:, 2:])
        np.testing.assert_array_equal(output[1, :2], [1., 0.])

    def test_repartition_can_cross_a_wider_block_and_reconnect_group(self):
        layout = np.array([[0., 0., 1., 1.], [1., 0., 2., 1.], [3., 0., 1., 1.]])
        flags = np.zeros((3, 5))
        flags[0, 1] = 1
        flags[[0, 2], 3] = 1
        problem = problem_for(layout, flags)
        budget = SearchBudget(seconds=1., solve_fraction=1., perimeter=False)
        output, work = refine(problem, layout, 1., budget=budget)
        self.assertEqual(work["action"], ("swap_divider", 2, 1))
        self.assertEqual(work["soft_after"], (0, 0, 0))
        self.assertTrue(check_layout(problem, output).is_feasible)
        np.testing.assert_array_equal(output[:, 0], [0., 2., 1.])
        np.testing.assert_array_equal(output[:, 2:], layout[:, 2:])


if __name__ == "__main__":
    unittest.main()
