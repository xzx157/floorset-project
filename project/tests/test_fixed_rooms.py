"""Fixed-room LP invariants and independent checks of room geometry."""

import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

from project.ml.layout_refinement.geometry import (
    FixedRooms, GeometryConfig, InputObjective, ProblemInput, SeparationTopology,
    as_fixed_rooms, check_layout, evaluate_soft_constraints, optimize_geometry,
)

backend = importlib.import_module(optimize_geometry.__module__)
linear = importlib.import_module("project.ml.layout_refinement.experiments.versions.v001_lp_geometry.geometry")


def problem(layout, flags=None, known=None, b2b=(), p2b=(), pins=()):
    r = np.asarray(layout, dtype=float).reshape(-1, 4)
    n = len(r)
    return ProblemInput.from_solve(n, r[:, 2:].prod(axis=1), b2b, p2b, pins,
                                  np.zeros((n, 5)) if flags is None else flags, known)


class FixedRoomGeometryTests(unittest.TestCase):
    def solve(self, p, rooms, warm, config=None):
        before = rooms.as_dict()
        result = optimize_geometry(p, rooms, warm, 2., seed=7, config=config)
        self.assertEqual(result.status, "ok", result.diagnostics)
        self.assertEqual(result.schema_version, 2)
        self.assertTrue(check_layout(p, result.layout, rooms).is_feasible)
        self.assertEqual(rooms.as_dict(), before)
        np.testing.assert_array_equal(result.layout[:, 2:], rooms.block_sizes)
        self.assertLessEqual(result.diagnostics["lp_calls"], 1)
        self.assertEqual(result.diagnostics["rooms_sha256"], rooms.fingerprint)
        return result

    def test_pin_cannot_pull_block_or_room_outside_its_given_room(self):
        warm = np.array([[4., 8., 1., 1.]])
        p = problem(warm, p2b=[[0, 0, 1]], pins=[[100., 8.5]])
        rooms = FixedRooms([[4., 8., 5., 1.]], [0], [[1., 1.]])
        result = self.solve(p, rooms, warm)
        np.testing.assert_array_equal(result.layout, [[8., 8., 1., 1.]])
        self.assertEqual(result.diagnostics["fixed_frame"], [4., 8., 5., 1.])
        self.assertEqual(result.diagnostics["frame_variables"], 0)
        self.assertEqual(result.diagnostics["room_variables"], 0)
        self.assertEqual(result.diagnostics["size_variables"], 0)

    def test_block_filling_room_cannot_move_even_with_distant_pin(self):
        warm = np.array([[3., 2., 1., 1.]])
        p = problem(warm, p2b=[[0, 0, 1]], pins=[[100., 100.]])
        rooms = FixedRooms(warm, [0], [[1., 1.]])
        result = self.solve(p, rooms, warm)
        np.testing.assert_array_equal(result.layout, warm)

    def test_room_slack_is_used_to_reach_minimum_pair_distance(self):
        warm = np.array([[0., 0., 1., 1.], [5., 1., 1., 1.]])
        p = problem(warm, b2b=[[0, 1, 2]])
        rooms = FixedRooms([[0., 0., 3., 2.], [3., 0., 3., 2.]], [0, 1], np.ones((2, 2)))
        result = self.solve(p, rooms, warm)
        self.assertAlmostEqual(result.diagnostics["final_metrics"]["wire"], 2., places=7)
        self.assertLess(result.cost, InputObjective(p).measure(warm)[0])

    def test_native_lp_contains_only_offsets_and_no_area_objective(self):
        warm = np.array([[0., 0., 1., 1.], [1., 0., 1., 1.]])
        rooms = FixedRooms(warm, [0, 1], np.ones((2, 2)))
        with patch.object(linear, "linprog", wraps=linear.linprog) as solve:
            result = self.solve(problem(warm), rooms, warm,
                                GeometryConfig(gap_weight=0., movement_weight=0.))
        cost = np.asarray(solve.call_args.args[0])
        np.testing.assert_array_equal(cost, np.zeros(8))  # 4 offsets + 4 L1 auxiliaries.
        self.assertEqual(solve.call_args.kwargs["bounds"][:4], [(0., 0.)] * 4)
        self.assertNotIn("area", result.diagnostics["lp_objective_terms"])

    def test_native_thread_and_remaining_time_limits_are_preserved(self):
        warm = np.array([[0., 0., 1., 1.]])
        rooms = FixedRooms([[0., 0., 3., 1.]], [0], [[1., 1.]])
        highs = importlib.import_module("scipy.optimize._linprog_highs")
        with patch.object(highs, "_highs_wrapper", wraps=highs._highs_wrapper) as call:
            self.solve(problem(warm), rooms, warm)
        options = call.call_args.args[-1]
        self.assertEqual(options["threads"], 2)
        self.assertGreater(options["time_limit"], 0.)
        self.assertLessEqual(options["time_limit"], 2.)

    def test_new_room_assignment_cannot_fall_back_to_old_outside_layout(self):
        warm = np.array([[10., 10., 1., 1.], [12., 10., 1., 1.]])
        rooms = FixedRooms([[0., 0., 1., 1.], [1., 0., 1., 1.]], [0, 1], np.ones((2, 2)))
        p = problem(warm, p2b=[[0, 0, 10]], pins=[[10.5, 10.5]])
        self.assertFalse(check_layout(p, warm, rooms).is_feasible)
        result = self.solve(p, rooms, warm)
        np.testing.assert_array_equal(result.layout, rooms.rooms)

    def test_does_not_change_given_dimensions_to_fit_room(self):
        warm = np.array([[0., 0., 1., 1.]])
        rooms = FixedRooms([[0., 0., .5, 2.]], [0], [[1., 1.]])
        result = optimize_geometry(problem(warm), rooms, warm, 2.)
        self.assertEqual(result.status, "infeasible")
        self.assertEqual(result.diagnostics["reason"], "block_does_not_fit_room")
        self.assertEqual(result.diagnostics["lp_calls"], 0)
        self.assertIsNone(result.layout)

    def test_preplaced_outside_its_room_is_infeasible_without_moving_room(self):
        warm = np.array([[4., 0., 1., 1.]])
        rooms = FixedRooms([[0., 0., 2., 1.]], [0], [[1., 1.]])
        p = problem(warm, flags=[[0, 1, 0, 0, 0]], known=warm)
        result = optimize_geometry(p, rooms, warm, 2.)
        self.assertEqual(result.status, "infeasible")
        self.assertEqual(result.diagnostics["reason"], "preplaced_outside_assigned_room")
        self.assertIsNone(result.layout)

    def test_fixed_size_conflict_is_not_repaired_by_z_search(self):
        warm = np.array([[0., 0., 2., .5]])
        p = problem(warm, flags=[[1, 0, 0, 0, 0]], known=[[-1., -1., 2., .5]])
        rooms = FixedRooms([[0., 0., 3., 2.]], [0], [[1., 1.]])
        result = optimize_geometry(p, rooms, warm, 2.)
        self.assertEqual(result.status, "infeasible")
        self.assertEqual(result.diagnostics["reason"], "fixed_size_mismatch")
        self.assertIsNone(result.layout)

    def test_preplaced_bits_and_nonidentity_mapping_are_preserved(self):
        warm = np.array([[4., 3., 1., 1.], [2., 3., 1., 1.]])
        flags = np.zeros((2, 5)); flags[0, 1] = 1
        p = problem(warm, flags=flags, known=warm, b2b=[[0, 1, 1]])
        rooms = FixedRooms([[2., 3., 2., 2.], [4., 3., 2., 2.]], [1, 0], np.ones((2, 2)))
        result = self.solve(p, rooms, warm)
        np.testing.assert_array_equal(result.layout[0], warm[0])
        self.assertGreaterEqual(result.layout[0, 0], 4.)
        self.assertLessEqual(result.layout[1, 0] + 1., 4.)

    def test_given_free_size_with_wrong_area_is_infeasible(self):
        warm = np.array([[0., 0., 1., 1.]])
        rooms = FixedRooms([[0., 0., 3., 2.]], [0], [[2., 1.]])
        result = optimize_geometry(problem(warm), rooms, warm, 2.)
        self.assertEqual(result.status, "infeasible")
        self.assertEqual(result.diagnostics["reason"], "given_sizes_violate_area")

    def test_adjacent_rooms_can_repair_true_group_contact(self):
        warm = np.array([[0., 0., 1., 1.], [5., 1., 1., 1.]])
        p = problem(warm, flags=[[0, 0, 0, 1, 0]] * 2)
        rooms = FixedRooms([[0., 0., 3., 2.], [3., 0., 3., 2.]], [0, 1], np.ones((2, 2)))
        result = self.solve(p, rooms, warm)
        self.assertEqual(result.soft_violations.grouping_violations, 0)
        self.assertEqual(result.diagnostics["group_contact_edges"], 1)

    def test_empty_room_separating_blocks_does_not_allow_cross_room_contact(self):
        warm = np.array([[0., 0., 1., 1.], [4., 0., 1., 1.]])
        rooms = FixedRooms([[0., 0., 2., 1.], [2., 0., 1., 1.], [3., 0., 2., 1.]],
                           [0, 2], np.ones((2, 2)))
        p = problem(warm, flags=[[0, 0, 0, 1, 0]] * 2, b2b=[[0, 1, 1]])
        result = self.solve(p, rooms, warm)
        self.assertEqual(result.soft_violations.grouping_violations, 1)
        self.assertEqual(result.diagnostics["group_contact_edges"], 0)
        self.assertEqual(len(result.layout), 2)

    def test_point_only_room_adjacency_is_not_a_group_contact_edge(self):
        warm = np.array([[0., 0., 1., 1.], [1., 1., 1., 1.]])
        rooms = FixedRooms([[0, 0, 1, 1], [1, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1]],
                           [0, 3], np.ones((2, 2)))
        result = self.solve(problem(warm, flags=[[0, 0, 0, 1, 0]] * 2), rooms, warm)
        self.assertEqual(result.soft_violations.grouping_violations, 1)
        self.assertEqual(result.diagnostics["group_contact_edges"], 0)

    def test_room_frame_is_not_substituted_for_actual_block_bbox(self):
        close = np.array([[2., 0., 1., 1.], [3., 0., 1., 1.]])
        far = np.array([[0., 0., 1., 1.], [5., 0., 1., 1.]])
        rooms = FixedRooms([[0., 0., 3., 1.], [3., 0., 3., 1.]], [0, 1], np.ones((2, 2)))
        p = problem(close, flags=[[0, 0, 0, 0, 1], [0, 0, 0, 0, 2]])
        for layout in (close, far):
            self.assertTrue(check_layout(p, layout, rooms).is_feasible)
            self.assertEqual(evaluate_soft_constraints(p, layout).boundary_violations, 0)
        self.assertEqual(InputObjective(p).measure(close)[2]["bbox_area"], 2.)
        self.assertEqual(InputObjective(p).measure(far)[2]["bbox_area"], 6.)
        self.assertEqual(rooms.frame[2:].prod(), 6.)

    def test_plain_dag_and_none_are_rejected_instead_of_guessing_rooms(self):
        warm = np.array([[0., 0., 1., 1.]])
        for unknown in (None, SeparationTopology(), {"encoding": "separation_dag/v1", "x_edges": [], "y_edges": []}):
            result = optimize_geometry(problem(warm), unknown, warm, 2.)
            self.assertEqual(result.status, "error")
            self.assertIn("fixed_rooms/v1", result.diagnostics["error"])
            self.assertEqual(result.diagnostics["lp_calls"], 0)

    def test_zero_budget_native_timeout_and_error_return_no_candidate(self):
        warm = np.array([[0., 0., 1., 1.]])
        rooms = FixedRooms([[0., 0., 2., 1.]], [0], [[1., 1.]])
        p = problem(warm)
        zero = optimize_geometry(p, rooms, warm, 0.)
        self.assertEqual(zero.status, "timeout")
        self.assertEqual(zero.diagnostics["lp_calls"], 0)
        self.assertIsNone(zero.layout)
        for native, status in ((SimpleNamespace(status=1), "timeout"),
                               (SimpleNamespace(status=4, success=False, x=None, message="bad"), "error")):
            with patch.object(linear, "linprog", return_value=native):
                result = optimize_geometry(p, rooms, warm, 2.)
            self.assertEqual(result.status, status)
            self.assertIsNone(result.layout)
        np.testing.assert_array_equal(warm, [[0., 0., 1., 1.]])

    def test_empty_instance(self):
        warm = np.empty((0, 4))
        rooms = FixedRooms([], [], [])
        result = self.solve(problem(warm), rooms, warm)
        self.assertEqual(result.cost, 1.)
        self.assertEqual(result.diagnostics["lp_calls"], 0)


class FixedRoomValidationTests(unittest.TestCase):
    def test_room_arrays_are_copied_readonly_and_dict_roundtrips(self):
        raw = np.array([[0., 0., 2., 1.]])
        decoded = FixedRooms(raw, [0], [[1., 1.]])
        raw[0, 2] = 100.
        self.assertEqual(decoded.rooms[0, 2], 2.)
        with self.assertRaises(ValueError):
            decoded.rooms[0, 0] = 1.
        clone = as_fixed_rooms(decoded.as_dict())
        self.assertEqual(decoded.fingerprint, clone.fingerprint)

    def test_overlapping_rooms_or_missing_empty_space_are_rejected(self):
        for rooms in ([[0., 0., 2., 1.], [1., 0., 2., 1.]],
                      [[0., 0., 1., 1.], [2., 0., 1., 1.]]):
            with self.assertRaises(ValueError):
                FixedRooms(rooms, [0, 1], np.ones((2, 2)))

    def test_room_assignment_must_be_injective_and_in_range(self):
        for mapping in ([0, 0], [0, 2], [0, .5]):
            with self.assertRaises(ValueError):
                FixedRooms([[0, 0, 1, 1], [1, 0, 1, 1]], mapping, np.ones((2, 2)))

    def test_degenerate_empty_room_is_not_an_actual_block(self):
        decoded = FixedRooms([[0, 0, 1, 1], [1, 0, 0, 1], [1, 0, 1, 1]],
                             [0, 2], np.ones((2, 2)))
        self.assertEqual(len(decoded.rooms), 3)
        self.assertEqual(len(decoded.block_sizes), 2)
        polygons = [box(x, y, x + w, y + h) for x, y, w, h in decoded.rooms if w > 0 and h > 0]
        self.assertAlmostEqual(unary_union(polygons).area, 2.)

    def test_checker_rejects_room_crossing_and_size_change(self):
        warm = np.array([[0., 0., 1., 1.], [2., 0., 1., 1.]])
        decoded = FixedRooms([[0, 0, 2, 1], [2, 0, 2, 1]], [0, 1], np.ones((2, 2)))
        p = problem(warm)
        moved = warm.copy(); moved[1, 0] = 4.
        self.assertEqual(check_layout(p, moved, decoded).room_violations, 1)
        resized = warm.copy(); resized[0, 2:] = [.5, 2.]
        self.assertEqual(check_layout(p, resized, decoded).size_violations, 1)


if __name__ == "__main__":
    unittest.main()
