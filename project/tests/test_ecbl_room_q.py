"""Synthetic ECBL room exchanges and finite-horizon policy checks."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from project.ml.layout_refinement.experiments.versions.v067_ecbl_room_q.policy import (
    DISCOUNT, FAILURE_COST, Policy, fit,
)
from project.ml.layout_refinement.experiments.versions.v067_ecbl_room_q.search import refine
from project.ml.layout_refinement.geometry import ProblemInput, check_layout, evaluate_soft_constraints

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "iccad2026contest"), *sys.path]):
    from project.ml.initial_placement.experiments.versions.v160_ecbl_room_q import my_optimizer as entry


def left_gap(*, anchor=False, boundary=1, pin=False):
    """Leave a two-unit vacancy at the left end of the upper row."""
    layout = np.array([[0., 0., 1., 1.], [2., 1., 1., 1.]])
    flags = np.zeros((2, 5), dtype=int)
    flags[0, 1] = 1
    flags[1, 1] = anchor
    flags[1, 4] = boundary
    problem = ProblemInput(2, [1., 1.], [], [[0, 1, 1.]] if pin else [],
                           [[2.5, 1.5]] if pin else [], flags, layout)
    return problem, layout


class RoomSearchTests(unittest.TestCase):
    def run_search(self, problem, layout, budget=8, policy=None):
        before = layout.copy()
        output, stats = refine(problem, layout, budget=budget, policy=policy)
        np.testing.assert_array_equal(layout, before)
        self.assertTrue(check_layout(problem, output).is_feasible)
        rigid = problem.constraints[:, :2].any(axis=1)
        np.testing.assert_array_equal(output[rigid, 2:], before[rigid, 2:])
        anchored = problem.constraints[:, 1] > 0
        np.testing.assert_array_equal(output[anchored], before[anchored])
        self.assertGreaterEqual(stats["seconds"], 0.)
        self.assertLessEqual(stats["trials"], min(budget, stats["actions"]))
        if not stats["accepted"]:
            np.testing.assert_array_equal(output, before)
            self.assertEqual(stats["bound"], 1.)
        return output, stats

    def test_zero_budget_keeps_unsatisfied_start(self):
        _, stats = self.run_search(*left_gap(), budget=0)
        self.assertEqual(stats["trials"], 0)
        self.assertFalse(stats["accepted"])

    def test_no_work_when_requested_wall_is_already_satisfied(self):
        _, stats = self.run_search(*left_gap(boundary=2))
        self.assertEqual(stats["trials"], 0)
        self.assertFalse(stats["accepted"])

    def test_no_work_when_only_target_is_preplaced(self):
        problem, layout = left_gap(anchor=True)
        self.assertEqual(evaluate_soft_constraints(problem, layout).boundary_violations, 1)
        _, stats = self.run_search(problem, layout)
        self.assertFalse(stats["accepted"])
        self.assertEqual(stats["trials"], 0)

    def test_vacancy_restores_left_boundary(self):
        problem, layout = left_gap()
        self.assertEqual(evaluate_soft_constraints(problem, layout).boundary_violations, 1)
        output, stats = self.run_search(problem, layout)
        self.assertTrue(stats["accepted"])
        self.assertGreater(stats["trials"], 0)
        self.assertLess(stats["bound"], 1.)
        self.assertEqual(evaluate_soft_constraints(problem, output).total_soft_violations, 0)

    def test_exchange_of_fixed_shape_blocks_stops_on_first_success(self):
        layout = np.array([[0., 0., 1., 1.], [1., 0., 1., 1.]])
        flags = [[1, 0, 0, 0, 2], [1, 0, 0, 0, 1]]
        problem = ProblemInput(2, [1., 1.], [[0, 1, 1.]], [], [], flags, layout)
        output, stats = self.run_search(problem, layout)
        self.assertTrue(stats["accepted"])
        self.assertEqual(stats["trials"], 1)
        np.testing.assert_array_equal(output, layout[::-1])

    def test_tangential_offset_follows_heavier_pin(self):
        layout = np.array([[0., 0., 1., 1.], [2., 1., 1., 1.], [0., 4., 1., 1.]])
        flags = [[0, 1, 0, 0, 0], [1, 0, 0, 0, 1], [0, 1, 0, 0, 0]]
        problem = ProblemInput(3, np.ones(3), [], [[0, 1, 1.], [1, 1, 3.]],
                               [[.5, 1.5], [.5, 3.]], flags, layout)
        output, stats = self.run_search(problem, layout)
        self.assertTrue(stats["accepted"])
        np.testing.assert_allclose(output[1, :2] + .5 * output[1, 2:], [.5, 3.])

    def test_zero_wire_guard_rejects_vacancy_move(self):
        # The one pin coincides with the free block's center. Any repair would
        # increase wire length from zero, with no finite relative bound.
        _, stats = self.run_search(*left_gap(pin=True))
        self.assertGreater(stats["trials"], 0)
        self.assertFalse(stats["accepted"])

    def test_failed_action_is_masked_out_on_the_next_probe(self):
        # Two left-edge vacancies, both incompatible with the zero-wire guard.
        layout = np.array([[0., 0., 1., 1.], [2., 1., 1., 1.], [1., 2., 1., 1.]])
        flags = np.zeros((3, 5), dtype=int)
        flags[[0, 2], 1] = 1
        flags[1, 4] = 1
        problem = ProblemInput(3, np.ones(3), [], [[0, 1, 1.]], [[2.5, 1.5]], flags, layout)
        calls = []

        class LastAvailable:
            def choose(self, X, available, remaining):
                calls.append((remaining, np.flatnonzero(available).tolist()))
                return calls[-1][1][-1]

        _, stats = self.run_search(problem, layout, budget=2, policy=LastAvailable())
        self.assertEqual(calls, [(2, [0, 1]), (1, [0])])
        self.assertEqual(stats["trials"], 2)
        self.assertFalse(stats["accepted"])

    def test_reconnects_group_without_resizing_mib_members(self):
        layout = np.array([[0., 0., 1., 1.], [3., 0., 1., 1.]])
        flags = np.zeros((2, 5), dtype=int)
        flags[0, 1] = 1
        flags[:, 2:4] = 1
        problem = ProblemInput(2, [1., 1.], [[0, 1, 1.]], [], [], flags, layout)
        self.assertEqual(evaluate_soft_constraints(problem, layout).grouping_violations, 1)
        output, stats = self.run_search(problem, layout)
        self.assertTrue(stats["accepted"])
        np.testing.assert_array_equal(output[:, 2:], layout[:, 2:])
        self.assertEqual(evaluate_soft_constraints(problem, output).total_soft_violations, 0)


class RoomQPolicyTests(unittest.TestCase):
    def test_failed_probe_backs_up_discounted_next_failure(self):
        # All features vanish after centering. An unpenalized intercept gives
        # the exact same value for every probe when every outcome is failure.
        X = np.zeros((2, 1))
        policy, stats = fit([(X, np.zeros(2))], budget=2, seed=9)
        self.assertEqual(stats["trace"][0]["backups"], 0)
        self.assertEqual(stats["trace"][1]["backups"], 2)
        expected = -FAILURE_COST * np.array([1., 1. + DISCOUNT])
        np.testing.assert_allclose(policy.weights[:, -1], expected, atol=1e-12)

    def test_learned_choice_uses_absolute_indices_and_survives_reload(self):
        X = np.array([[-1., 0.], [0., 0.], [1., 0.]])
        policy, _ = fit([(X, np.array([0., 0., 1.]))], budget=2, seed=3)
        available = np.array([False, True, True])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "policy.npz"
            policy.save(path)
            restored = Policy.load(path, budget=2)
            with self.assertRaises(ValueError):
                Policy.load(path, budget=1)
        np.testing.assert_array_equal(policy.weights, restored.weights)
        self.assertEqual(restored.choose(X, available, 1), 2)
        self.assertEqual(restored.choose(X, available, 0), -1)
        available[2] = False
        self.assertEqual(restored.choose(X, available, 2), 1)
        available[1] = False
        self.assertEqual(restored.choose(X, available, 1), -1)

    def test_nonfinite_or_negative_training_outcomes_are_rejected(self):
        for bad in (-1., np.inf, np.nan):
            with self.subTest(gain=bad), self.assertRaises(ValueError):
                fit([(np.zeros((1, 2)), np.array([bad]))], budget=1, seed=0)


class IntegratedRoomTests(unittest.TestCase):
    def test_cache_is_local_and_does_not_change_parent_search(self):
        problem, layout = left_gap()
        original = entry.parent.ReferenceSlots
        run, cache = entry._capture_slots()
        _, independent = entry._capture_slots()
        budget = entry.parent.SearchBudget(seconds=2., solve_fraction=1.)
        before, old = entry.parent.refine(problem, layout, 2., budget=budget)
        after, new = run(problem, layout, 2., budget=budget)
        np.testing.assert_array_equal(before, after)
        self.assertEqual(old["accepted"], new["accepted"])
        self.assertIsInstance(cache.value, original)
        self.assertIsNone(independent.value)
        self.assertIs(entry.parent.ReferenceSlots, original)

    def test_parent_exchange_invalidates_old_embedding(self):
        problem, layout = left_gap()
        model = entry.MyOptimizer.__new__(entry.MyOptimizer)
        model._rooms = SimpleNamespace(value=None)
        model.room_policy = SimpleNamespace(budget=3)
        for parent_result in (layout, layout.copy()):
            def parent_search(*args, **kwargs):
                model._rooms.value = "cached"
                return parent_result, {"soft_after": (1, 0, 0), "seconds": .01}

            model._parent_search = parent_search
            with patch.object(entry.search, "refine", return_value=(parent_result, {"seconds": .02})) as spy:
                output, log = model._refine_topology(problem, layout, 1., 1)
                self.assertIs(output, parent_result)
                self.assertAlmostEqual(log["seconds"], .03)
                self.assertEqual(spy.call_args.kwargs["slots"], "cached" if parent_result is layout else None)


if __name__ == "__main__":
    unittest.main()
