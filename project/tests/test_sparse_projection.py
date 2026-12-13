"""Synthetic checks for sparse legalization, joint projection and wall costs."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import clarabel
import numpy as np

from project.ml.initial_placement.experiments.versions.v020_refined_reference.geometry import (
    emit, shared_shapes, valid_layout,
)
from project.ml.initial_placement.experiments.versions.v020_refined_reference.kernels import LayoutQuality
from project.ml.initial_placement.experiments.versions.v020_refined_reference.legalize import snap_tree
from project.ml.initial_placement.experiments.versions.v020_refined_reference.polish import primitives
from project.ml.initial_placement.experiments.versions.v048_exact_geometry.geometry import ConicRows
from project.ml.initial_placement.experiments.versions.v158_sparse_projection.projection import (
    area_rows, project, wire_model,
)

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "iccad2026contest"), *sys.path]):
    from project.ml.initial_placement.experiments.versions.v158_sparse_projection.my_optimizer import needs_position
    from project.ml.initial_placement.experiments.versions.v159_boundary_slack.my_optimizer import (
        repair, wall_cost,
    )


class SparseProjectionTests(unittest.TestCase):
    def test_wall_cost_combines_shared_shapes_and_omits_fixed_constants(self):
        flags = np.zeros((4, 5))
        flags[:, 4] = [6, 6, 9, 2]
        index = np.array([0, 0, 1, -1])
        # The right edge of block 3 includes a constant fixed width.
        x = np.array([0., 2., 3., 4.])
        y = np.array([1., 1., 2., 2.])
        point = np.r_[x, y, 1., 2., .8, .9, 6., 5.]
        cost = wall_cost(flags, index, len(point))
        expected = sum(6. - x[i] - 1. + 5. - y[i] - 2. for i in (0, 1))
        expected += x[2] + y[2] + (6. - x[3])
        self.assertAlmostEqual(cost @ point, expected)
        np.testing.assert_array_equal(cost[8:], [-2., -2., 0., 0., 3., 2.])

    def test_position_pass_only_for_repairable_violations(self):
        flags = np.zeros((2, 5))
        flags[:, 2:4] = 1
        flags[1, 4] = 8
        layout = np.array([[0., 0., 1., 1.], [1., 0., 1., .5]])
        empty = np.empty((0, 3))
        q = LayoutQuality(np.ones(2), flags, empty, empty, np.empty((0, 2)))
        self.assertFalse(needs_position(layout, flags, q))
        layout[1, 1] = .1
        self.assertTrue(needs_position(layout, flags, q))
        layout[1, :2] = [1.1, 0.]
        self.assertTrue(needs_position(layout, flags, q))

    def test_wall_penalty_closes_relaxed_gap_without_changing_strict_solution(self):
        layout = np.array([[0., 0., 1., 1.], [.1, 1., 1., 1.]])
        flags = np.zeros((2, 5))
        flags[0, 1] = 1
        flags[:, 4] = 1
        areas = np.ones(2)
        q = LayoutQuality(areas, flags, np.empty((0, 3)), np.array([[0., 1., 1.]]),
                          np.array([[.7, 1.5]]))

        def solve(strict, penalty):
            result, = repair(layout, areas, flags, layout, np.array([-1, -1]), [],
                             np.empty((0, 2)), np.zeros((2, 2, 4)), q, False, strict,
                             backend=clarabel, row_type=ConicRows, penalty=penalty)
            return result

        self.assertGreater(solve(False, 0.)[1, 0], 1e-4)
        self.assertLess(abs(solve(False, 2.)[1, 0]), 1e-6)
        np.testing.assert_array_equal(solve(True, 0.), solve(True, 2.))

    def test_wire_gradient_and_quadratic_upper_bound(self):
        # Repeated, reversed and nearly coincident edges exercise accumulation
        # and the curvature floor of the original reweighted quadratic.
        center = np.array([[.1, .8], [.102, .4], [.7, .4]])
        edges = np.array([[0, 1, 2.], [1, 0, .5], [1, 2, 3.], [1, 2, 1.]])
        pin_edges = np.array([[0, 1, .8], [1, 1, 1.5], [1, 0, .3]])
        pins = np.array([[.102, .402], [.5, .2]])
        quality = LayoutQuality(np.ones(3), np.zeros((3, 5)), edges, pin_edges, pins, 2.5)
        gradient, curvature = wire_model(center, quality)

        # Build the full block-block and pin incidence matrix independently.
        eye = np.eye(3)
        incidence = np.vstack((eye[quality.first] - eye[quality.second], eye[quality.pin_modules]))
        offsets = np.vstack((np.zeros((len(edges), 2)), quality.pin_coordinates))
        weights = np.r_[quality.weights, quality.pin_weights]
        residual = incidence @ center - offsets
        for axis in (0, 1):
            delta = residual[:, axis]
            coeff = .5 * weights / quality.wire_reference / np.maximum(abs(delta), .005)
            hessian = incidence.T @ np.diag(coeff) @ incidence
            np.testing.assert_allclose(gradient[:, axis], incidence.T @ (coeff * delta), atol=1e-12)
            # Positive semidefinite slack proves the upper bound for every displacement.
            slack = np.diag(curvature[:, axis]) - hessian
            self.assertGreaterEqual(np.linalg.eigvalsh(slack).min(), -1e-12)
            # Opposite unit shifts on this bipartite graph attain equality.
            np.testing.assert_allclose(slack @ [1., -1., 1.], 0., atol=1e-12)

    def test_empty_nets_have_zero_gradient_and_curvature(self):
        empty = np.empty((0, 3))
        quality = LayoutQuality(np.ones(2), np.zeros((2, 5)), empty, empty, np.empty((0, 2)))
        for field in wire_model(np.ones((2, 2)), quality):
            np.testing.assert_array_equal(field, np.zeros((2, 2)))

    def test_incompatible_shared_area_is_rejected(self):
        layout = np.array([[0., 0., 1., 1.], [1., 0., 1., 1.]])
        self.assertFalse(area_rows(ConicRows(), layout, np.array([1., 1.1]), [np.array([0, 1])]))

    def test_shared_shape_tangent_and_cone_use_tightest_member_bounds(self):
        layout = np.array([[0., 0., 2., .5], [2., 0., 2., .5]])
        rows = ConicRows()
        self.assertTrue(area_rows(rows, layout, np.array([1., 1.01]), [np.array([0, 1])]))
        matrix, rhs, _ = rows.matrix(8)
        # At the original 4:1 aspect ratio each bound is exact. The linear
        # slack must vanish at the upper bound and the SOC slack at the lower.
        def slacks(area):
            point = np.zeros(8)
            point[4:6] = np.sqrt(area) * np.array([2., .5])
            affine, apex, *tail = rhs - matrix @ point
            return affine, apex - np.linalg.norm(tail)

        lower, upper = .99004 * 1.01, 1.00996
        self.assertAlmostEqual(slacks(lower)[1], 0.)
        self.assertAlmostEqual(slacks(upper)[0], 0.)
        self.assertLess(slacks(lower - .001)[1], 0.)
        self.assertLess(slacks(upper + .001)[0], 0.)

    def test_projection_preserves_anchor_shared_shape_contacts_and_boundaries(self):
        layout = np.array([[0., 0., .4, .9], [.5, .1, .6, .8], [1.2, .1, .6, .8]])
        areas = np.array([.36, .48, .484])
        flags = np.zeros((3, 5), dtype=int)
        flags[0, :2] = 1
        flags[1:, 2] = 1
        flags[:, 3] = 1
        flags[:, 4] = [1, 8, 6]
        tree = np.array([[0, 1], [1, 2]])
        known = np.full_like(layout, -1.)
        known[0] = layout[0]
        base, index, groups = shared_shapes(layout, areas, flags, known)
        empty = np.empty((0, 3))
        quality = LayoutQuality(areas, flags, empty, empty, np.empty((0, 2)))
        result, = project(base, areas, flags, known, index, groups, tree, np.zeros((3, 3, 4)),
                          quality, True, True, clarabel, ConicRows)
        np.testing.assert_array_equal(result[0], known[0])
        np.testing.assert_array_equal(result[1, 2:], result[2, 2:])
        area = result[1, 2:].prod()
        self.assertGreaterEqual(area, .99004 * max(areas[1:]) - 1e-7)
        self.assertLessEqual(area, 1.00996 * min(areas[1:]) + 1e-7)
        # Apply the same rounding and contact snap as the solver's finish step.
        final = snap_tree(emit(result, flags, known, index < 0, base), flags, tree)
        self.assertTrue(valid_layout(final, areas, flags, known))
        self.assertEqual(primitives(final, quality)[2], 0)
