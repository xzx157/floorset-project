"""Synthetic geometry tests, with Shapely as an independent grouping oracle."""

import importlib
import math
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

# Keep the archived v001 regressions bound to their original implementation.
from project.ml.layout_refinement.experiments.versions.v001_lp_geometry.contracts import GeometryConfig, ProblemInput
from project.ml.layout_refinement.experiments.versions.v001_lp_geometry.checks import check_layout, evaluate_soft_constraints
from project.ml.layout_refinement.experiments.versions.v001_lp_geometry.geometry import optimize_geometry
from project.ml.layout_refinement.experiments.versions.v001_lp_geometry.objective import InputObjective
from project.ml.layout_refinement.experiments.versions.v001_lp_geometry.topology import (
    SeparationTopology, extract_topology, validate_topology,
)

backend = importlib.import_module(optimize_geometry.__module__)
checks = importlib.import_module(evaluate_soft_constraints.__module__)
FIXED_SIZES = GeometryConfig(max_shape_trials=0)


def make_problem(layout, *, flags=None, known=None, areas=None, b2b=(), p2b=(), pins=()):
    r = np.asarray(layout, dtype=float).reshape(-1, 4)
    n = len(r)
    return ProblemInput(n, r[:, 2:].prod(axis=1) if areas is None else areas,
                        np.asarray(b2b, dtype=float).reshape(-1, 3),
                        np.asarray(p2b, dtype=float).reshape(-1, 3),
                        np.asarray(pins, dtype=float).reshape(-1, 2),
                        np.zeros((n, 5), dtype=int) if flags is None else flags, known)


class GeometryTests(unittest.TestCase):
    def solve(self, problem, layout, topology=None, config=FIXED_SIZES):
        result = optimize_geometry(problem, topology, layout, 5.0, 17, config=config)
        self.assertEqual(result.status, "ok", result.diagnostics)
        self.assertTrue(check_layout(problem, result.layout, topology).is_feasible)
        return result

    def test_two_block_lp_reaches_analytic_wire_and_area_minimum(self):
        r = np.array([[3., 4., 1., 1.], [8., 4., 1., 1.]])
        problem = make_problem(r, b2b=[[0, 1, 2]])
        topology = SeparationTopology(((0, 1),))
        result = self.solve(problem, r, topology)
        metrics = result.diagnostics["final_metrics"]
        self.assertAlmostEqual(metrics["wire"], 2.0, places=7)
        self.assertAlmostEqual(metrics["bbox_area"], 2.0, places=7)
        self.assertLess(result.cost, InputObjective(problem).measure(r)[0])

    def test_fixed_pin_is_matched_by_module_center(self):
        r = np.array([[0., 0., 2., 1.]])
        problem = make_problem(r, p2b=[[0, 0, 3]], pins=[[10., 3.]])
        result = self.solve(problem, r)
        np.testing.assert_allclose(result.layout[0, :2] + result.layout[0, 2:] / 2, [10., 3.], atol=1e-8)
        self.assertAlmostEqual(result.diagnostics["final_metrics"]["wire"], 0., places=7)

    def test_preplaced_geometry_and_positive_bbox_origin_are_preserved(self):
        r = np.array([[4., 8., 1., 1.], [10., 12., 1., 1.]])
        flags = np.zeros((2, 5), dtype=int)
        flags[0, :2] = 1
        flags[0, 4] = 9
        known = np.full((2, 4), -1.)
        known[0] = r[0]
        problem = make_problem(r, flags=flags, known=known, b2b=[[0, 1, 1]])
        result = self.solve(problem, r)
        np.testing.assert_array_equal(result.layout[0], r[0])
        self.assertEqual(result.soft_violations.boundary_violations, 0)
        self.assertGreaterEqual(result.layout[:, 0].min(), 4.)
        self.assertGreaterEqual(result.layout[:, 1].min(), 8.)

    def test_fixed_shape_is_not_changed_by_z_trials(self):
        r = np.array([[6., 4., 2., .5], [10., 4., 1., 1.]])
        flags = np.zeros((2, 5), dtype=int)
        flags[0, 0] = 1
        known = np.full((2, 4), -1.)
        known[0, 2:] = r[0, 2:]
        problem = make_problem(r, flags=flags, known=known, areas=[9., 1.])
        result = self.solve(problem, r, config=GeometryConfig(max_shape_trials=4))
        np.testing.assert_array_equal(result.layout[0, 2:], known[0, 2:])

    def test_changed_topology_is_solved_instead_of_returning_old_layout(self):
        r = np.array([[0., 0., 1., 1.], [3., 0., 1., 1.]])
        problem = make_problem(r)
        reverse = SeparationTopology(((1, 0),))
        self.assertFalse(check_layout(problem, r, reverse).is_feasible)
        result = self.solve(problem, r, reverse)
        self.assertLessEqual(result.layout[1, 0] + result.layout[1, 2], result.layout[0, 0] + 1e-8)

    def test_conflicting_preplaced_topology_is_infeasible_without_bad_fallback(self):
        r = np.array([[0., 0., 1., 1.], [3., 0., 1., 1.]])
        flags = np.zeros((2, 5), dtype=int)
        flags[:, 1] = 1
        problem = make_problem(r, flags=flags, known=r)
        result = optimize_geometry(problem, SeparationTopology(((1, 0),)), r, 5., config=FIXED_SIZES)
        self.assertEqual(result.status, "infeasible", result.diagnostics)
        self.assertIsNone(result.layout)
        np.testing.assert_array_equal(problem.target_positions, r)

    def test_z_trials_can_fit_between_fixed_anchors(self):
        r = np.array([[0., 0., 1., 1.], [3., 0., 1., 1.], [4., 0., 3., 1. / 3.]])
        flags = np.zeros((3, 5), dtype=int)
        flags[:2, 1] = 1
        known = np.full((3, 4), -1.)
        known[:2] = r[:2]
        problem = make_problem(r, flags=flags, known=known)
        topology = SeparationTopology(((0, 2), (2, 1)))
        frozen = optimize_geometry(problem, topology, r, 5., config=FIXED_SIZES)
        self.assertEqual(frozen.status, "infeasible")
        result = self.solve(problem, r, topology, GeometryConfig(max_shape_trials=6))
        self.assertGreater(result.diagnostics["shape_trials"], 0)
        self.assertLessEqual(result.layout[2, 2], 2. + 1e-8)
        self.assertAlmostEqual(np.prod(result.layout[2, 2:]), 1., places=12)
        np.testing.assert_array_equal(result.layout[:2], r[:2])

    def test_equal_area_mib_group_changes_shape_together(self):
        r = np.array([[0., 0., 2., .5], [3., 0., .5, 2.]])
        flags = np.zeros((2, 5), dtype=int)
        flags[:, 2] = 1
        problem = make_problem(r, flags=flags)
        result = self.solve(problem, r, config=GeometryConfig(max_shape_trials=6))
        self.assertEqual(result.soft_violations.mib_violations, 0)
        np.testing.assert_array_equal(result.layout[0, 2:], result.layout[1, 2:])
        np.testing.assert_allclose(result.layout[:, 2:].prod(axis=1), [1., 1.], atol=1e-12)

    def test_group_gap_lp_repairs_actual_edge_contact(self):
        r = np.array([[0., 0., 1., 1.], [3., .3, 1., 1.]])
        flags = np.zeros((2, 5), dtype=int)
        flags[:, 3] = 1
        problem = make_problem(r, flags=flags)
        result = self.solve(problem, r)
        self.assertEqual(result.soft_violations.grouping_violations, 0)

    def test_inputs_are_copied_and_never_mutated(self):
        r = np.array([[0., 0., 1., 1.], [4., 0., 1., 1.]])
        original = r.copy()
        problem = make_problem(r)
        fields = (problem.area_targets, problem.constraints, problem.target_positions)
        copies = [x.copy() for x in fields]
        result = self.solve(problem, r)
        result.layout[:] = -10
        np.testing.assert_array_equal(r, original)
        for actual, expected in zip(fields, copies):
            np.testing.assert_array_equal(actual, expected)
            self.assertFalse(actual.flags.writeable)

    def test_zero_budget_and_native_timeout_return_no_candidate(self):
        r = np.array([[0., 0., 1., 1.]])
        problem = make_problem(r)
        zero = optimize_geometry(problem, None, r, 0.)
        self.assertEqual(zero.status, "timeout")
        self.assertEqual(zero.diagnostics["lp_calls"], 0)
        self.assertIsNone(zero.layout)
        with patch.object(backend, "linprog", return_value=SimpleNamespace(status=1)):
            result = optimize_geometry(problem, None, r, 5.)
        self.assertEqual(result.status, "timeout")
        self.assertIsNone(result.layout)

    def test_noninterruptible_solver_overrun_is_reported(self):
        r = np.array([[0., 0., 1., 1.]])

        def delayed(*args, **kwargs):
            time.sleep(.025)
            return SimpleNamespace(status=0)

        with patch.object(backend, "linprog", side_effect=delayed):
            result = optimize_geometry(make_problem(r), None, r, .02, config=FIXED_SIZES)
        self.assertEqual(result.status, "timeout")
        self.assertIsNone(result.layout)
        self.assertGreater(result.diagnostics["budget_overrun_seconds"], 0.)

    def test_solver_error_does_not_silently_accept_warm_start(self):
        r = np.array([[0., 0., 1., 1.]])
        failure = SimpleNamespace(status=4, success=False, x=None, message="numerical failure")
        with patch.object(backend, "linprog", return_value=failure):
            result = optimize_geometry(make_problem(r), None, r, 5.)
        self.assertEqual(result.status, "error")
        self.assertIsNone(result.layout)
        np.testing.assert_array_equal(r, [[0., 0., 1., 1.]])

    def test_invalid_budget_reports_error_without_nan_diagnostics(self):
        r = np.array([[0., 0., 1., 1.]])
        for budget in (-1, math.nan, math.inf, "bad", True):
            result = optimize_geometry(make_problem(r), None, r, budget)
            self.assertEqual(result.status, "error")
            self.assertIsNone(result.layout)
            self.assertIsNone(result.diagnostics["budget_seconds"])

    def test_empty_instance(self):
        r = np.empty((0, 4))
        result = self.solve(make_problem(r), r)
        self.assertEqual(result.layout.shape, (0, 4))
        self.assertEqual(result.cost, 1.)
        self.assertEqual(result.soft_violations.violations_relative, 0.)

    def test_old_scipy_fails_explicitly_instead_of_ignoring_thread_limit(self):
        r = np.array([[0., 0., 1., 1.]])
        with patch.object(backend, "scipy_version", "1.8.0"):
            result = optimize_geometry(make_problem(r), None, r, 5.)
        self.assertEqual(result.status, "error")
        self.assertIn("SciPy >= 1.11.4", result.diagnostics["error"])

    def test_thread_and_time_limits_reach_the_native_highs_call(self):
        highs = importlib.import_module("scipy.optimize._linprog_highs")
        r = np.array([[0., 0., 1., 1.], [4., 0., 1., 1.]])
        with patch.object(highs, "_highs_wrapper", wraps=highs._highs_wrapper) as native:
            result = optimize_geometry(make_problem(r), None, r, 1., config=FIXED_SIZES)
        self.assertEqual(result.status, "ok", result.diagnostics)
        self.assertEqual(native.call_count, 1)
        options = native.call_args.args[-1]
        self.assertEqual(options["threads"], 2)
        self.assertGreater(options["time_limit"], 0.)
        self.assertLessEqual(options["time_limit"], 1.)

    def test_self_edge_does_not_create_a_false_position_constraint(self):
        r = np.array([[2., 3., 1., 1.]])
        problem = make_problem(r, b2b=[[0, 0, 100]], p2b=[[0, 0, 1]], pins=[[.5, .5]])
        result = self.solve(problem, r)
        self.assertAlmostEqual(result.diagnostics["final_metrics"]["wire"], 0., places=6)

    def test_grid_with_mixed_anchors_remains_legal_and_proxy_does_not_worsen(self):
        rng = np.random.default_rng(42)
        for n in (6, 12):
            ids = np.arange(n)
            r = np.c_[3 * (ids % 4), 3 * (ids // 4), np.ones(n), np.ones(n)].astype(float)
            flags = np.zeros((n, 5), dtype=int)
            flags[[0, n - 1], 1] = 1
            flags[:, 3] = 1 + ids // 3
            known = np.full((n, 4), -1.); known[[0, n - 1]] = r[[0, n - 1]]
            edges = np.c_[rng.integers(0, n, (2 * n, 2)), rng.random(2 * n)]
            problem = make_problem(r, flags=flags, known=known, b2b=edges)
            result = self.solve(problem, r, config=GeometryConfig(max_shape_trials=4))
            self.assertLessEqual(result.cost, InputObjective(problem).measure(r)[0] + 1e-12)
            np.testing.assert_array_equal(result.layout[[0, n - 1]], r[[0, n - 1]])

    def test_seed_repeatability_and_fixed_input_objective(self):
        r = np.array([[0., 0., 1., 1.], [4., 2., 1., 1.]])
        problem = make_problem(r, b2b=[[0, 1, 1]])
        a = optimize_geometry(problem, None, r, 5., seed=11, config=FIXED_SIZES)
        b = optimize_geometry(problem, None, r, 5., seed=11, config=FIXED_SIZES)
        self.assertEqual(a.status, "ok")
        self.assertEqual(b.status, "ok")
        np.testing.assert_array_equal(a.layout, b.layout)
        self.assertEqual(a.objective_id, b.objective_id)
        self.assertEqual(a.objective_id, InputObjective(problem).objective_id)


class InputAndTopologyTests(unittest.TestCase):
    def test_masking_removes_unknown_geometry(self):
        r = np.array([[0., 0., 1., 1.], [3., 0., 2., 1.], [5., 0., 1., 1.]])
        flags = np.zeros((3, 5), dtype=int)
        flags[1, 0] = 1
        flags[2, 1] = 1
        problem = make_problem(r, flags=flags, known=r)
        np.testing.assert_array_equal(problem.target_positions[0], [-1.] * 4)
        np.testing.assert_array_equal(problem.target_positions[1], [-1., -1., 2., 1.])
        np.testing.assert_array_equal(problem.target_positions[2], r[2])

    def test_solve_adapter_strips_padding_without_renumbering_blocks(self):
        problem = ProblemInput.from_solve(2, [1., 2., -1.],
            [[0, 1, 2], [-1, -1, -1]], [[-1, -1, 0]], [],
            [[0] * 5, [0] * 5, [-1] * 5])
        np.testing.assert_array_equal(problem.area_targets, [1., 2.])
        np.testing.assert_array_equal(problem.b2b_connectivity, [[0, 1, 2]])
        self.assertEqual(problem.p2b_connectivity.shape, (0, 3))

    def test_missing_fixed_geometry_and_bad_endpoint_are_rejected(self):
        r = np.array([[0., 0., 1., 1.]])
        with self.assertRaises(ValueError):
            make_problem(r, flags=[[1, 0, 0, 0, 0]])
        with self.assertRaises(ValueError):
            make_problem(r, b2b=[[0, .5, 1]])

    def test_transitive_edges_cover_nonadjacent_pairs(self):
        r = np.array([[0., 0., 1., 1.], [2., 0., 1., 1.], [4., 0., 1., 1.]])
        topology = extract_topology(r)
        self.assertEqual(topology.x_edges, ((0, 1), (1, 2)))
        validate_topology(topology, 3)
        self.assertEqual(topology.as_dict()["encoding"], "separation_dag/v1")

    def test_cycles_duplicate_edges_and_missing_coverage_are_rejected(self):
        with self.assertRaises(ValueError):
            SeparationTopology(((0, 1), (0, 1)))
        for topology in (SeparationTopology(((0, 1), (1, 0))), SeparationTopology()):
            with self.assertRaises(ValueError):
                validate_topology(topology, 2)
            r = np.array([[0., 0., 1., 1.], [3., 0., 1., 1.]])
            result = optimize_geometry(make_problem(r), topology, r, 5.)
            self.assertEqual(result.status, "error")
            self.assertIsNone(result.layout)

    def test_hard_checker_detects_area_overlap_negative_and_fixed_changes(self):
        r = np.array([[0., 0., 1., 1.], [2., 0., 1., 1.]])
        problem = make_problem(r)
        bad = r.copy(); bad[0, 2] = 1.02
        self.assertEqual(check_layout(problem, bad).area_violations, 1)
        bad = r.copy(); bad[1, 0] = .5
        self.assertEqual(check_layout(problem, bad).overlap_violations, 1)
        bad = r.copy(); bad[0, 0] = -1e-12
        self.assertFalse(check_layout(problem, bad).is_feasible)
        flags = np.zeros((2, 5), dtype=int); flags[0, 1] = 1
        anchored = make_problem(r, flags=flags, known=r)
        bad = r.copy(); bad[0, 1] = .01
        self.assertEqual(check_layout(anchored, bad).dimension_violations, 1)


class SoftConstraintTests(unittest.TestCase):
    def test_all_three_counts_and_normalization(self):
        r = np.array([[4., 8., 1., 1.], [5., 8., 1., 1.],
                      [7., 8., 2., .5], [7., 9., 1., 1.]])
        flags = np.zeros((4, 5), dtype=int)
        flags[:, 2:4] = 1
        flags[:, 4] = [9, 1, 6, 4]
        result = evaluate_soft_constraints(make_problem(r, flags=flags), r)
        self.assertEqual(result.boundary_violations, 2)
        self.assertEqual(result.grouping_violations, 2)
        self.assertEqual(result.mib_violations, 1)
        self.assertEqual(result.total_soft_violations, 5)
        self.assertEqual(result.max_possible_violations, 10)
        self.assertEqual(result.violations_relative, .5)

    def test_group_components_match_shapely_union(self):
        cases = []
        for x in (1., 1. + 1e-12, 1. - 1e-12):
            for y in (0., 1.):
                cases.append(np.array([[0., 0., 1., 1.], [x, y, 1., 1.]]))
        rng = np.random.default_rng(20261122)
        for _ in range(40):
            cases.append(np.c_[rng.integers(0, 6, (12, 2)), rng.integers(1, 3, (12, 2))].astype(float))
        for r in cases:
            merged = unary_union([box(x, y, x + w, y + h) for x, y, w, h in r])
            expected = len(merged.geoms) if merged.geom_type == "MultiPolygon" else 1
            self.assertEqual(checks.group_components(r), expected)

    def test_corner_has_one_violation_and_zero_soft_constraints_has_zero_rate(self):
        r = np.array([[0., 0., 1., 1.], [3., 3., 1., 1.]])
        flags = np.zeros((2, 5), dtype=int); flags[1, 4] = 9
        value = evaluate_soft_constraints(make_problem(r, flags=flags), r)
        self.assertEqual(value.boundary_violations, 1)
        self.assertEqual(value.max_possible_violations, 1)
        plain = evaluate_soft_constraints(make_problem(r), r)
        self.assertEqual(plain.max_possible_violations, 0)
        self.assertEqual(plain.violations_relative, 0.)

    def test_input_objective_is_invariant_under_consistent_physical_scaling(self):
        r = np.array([[1., 2., 1., 1.], [4., 2., 2., 2.]])
        a = make_problem(r, b2b=[[0, 1, 2]], p2b=[[0, 0, 1]], pins=[[0., 4.]])
        b = make_problem(r * 2.5, b2b=[[0, 1, 2]], p2b=[[0, 0, 1]], pins=[[0., 10.]])
        self.assertAlmostEqual(InputObjective(a).measure(r)[0], InputObjective(b).measure(r * 2.5)[0], places=12)


if __name__ == "__main__":
    unittest.main()
