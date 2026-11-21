"""Exact wire support planes, shared-area cones and safe output acceptance."""

import importlib
import unittest
import numpy as np

PACKAGE = 'project.ml.initial_placement.experiments.versions.'
joint = importlib.import_module(PACKAGE+'v012_shape_restoration.neighborhood')
neural = importlib.import_module(PACKAGE+'v014_neural_portfolio.neural_candidates')
multi = importlib.import_module(PACKAGE+'v016_guarded_multistart.multistart')
accurate = importlib.import_module(PACKAGE+'v020_refined_reference.polish')
guided = importlib.import_module(PACKAGE+'v020_refined_reference.neighborhood')
proxy = importlib.import_module(PACKAGE+'v020_refined_reference.proxy')


class ShapeNeighborhoodTests(unittest.TestCase):
    def test_wire_support_plane_is_global_lower_bound(self):
        rng = np.random.default_rng(20261122)
        n = 6; flags = np.zeros((n, 5)); areas = np.ones(n)
        b2b = np.c_[rng.integers(0, n, 24), rng.integers(0, n, 24), rng.random(24)]
        p2b = np.c_[rng.integers(0, 3, 10), rng.integers(0, n, 10), rng.random(10)]
        pins = rng.random((3, 2)); quality = joint.LayoutQuality(areas, flags, b2b, p2b, pins)
        index = np.array([0, 0, 1, 1, -1, -1]); size = 2*n+4+5
        base = np.c_[rng.random((n, 2)), np.ones((n, 2))]
        value, gradient = joint.wire_plane(base, quality, index, size)

        def variables(r):
            x = np.zeros(size); x[:2*n] = r[:, :2].T.reshape(-1)
            x[2*n:2*n+4] = r[[0, 2], 2:].reshape(-1)
            return x

        origin = variables(base)
        for _ in range(100):
            new = base.copy(); new[:, :2] += rng.normal(0, .5, (n, 2))
            new[:2, 2:] = rng.uniform(.5, 2, 2); new[2:4, 2:] = rng.uniform(.5, 2, 2)
            support = value+np.dot(gradient, variables(new)-origin)
            self.assertLessEqual(support, quality.wire(new)+1e-10)

    def test_wire_gradient_matches_finite_difference(self):
        r = np.array([[.12, .4, .8, 1.], [2., 3., .9, 1.], [4., .1, 1.1, 1.]])
        q = joint.LayoutQuality(np.ones(3), np.zeros((3, 5)), np.array([[0., 1., 2.], [1., 2., .5]]),
                                np.array([[0., 1., .3]]), np.array([[.1, .2]]))
        _, g = joint.wire_plane(r, q, np.arange(3), 17)
        for i in range(3):
            for axis in range(4):
                a = r.copy(); b = r.copy(); a[i, axis] += 1e-6; b[i, axis] -= 1e-6
                k = i+axis*3 if axis < 2 else 6+2*i+axis-2
                self.assertAlmostEqual(g[k], (q.wire(a)-q.wire(b))/2e-6, places=6)

    def test_true_boundary_frame_can_have_positive_origin(self):
        r = np.array([[4., 8., 1., 1.], [4., 9., 1., 1.]])
        flags = np.zeros((2, 5)); flags[:, 4] = 1
        self.assertTrue(joint.boundary_satisfied(r, flags).all())
        flags[1, 4] = 8
        self.assertFalse(joint.boundary_satisfied(r, flags)[1])

    def test_joint_cones_preserve_shared_shape_and_preplaced_bits(self):
        r = np.array([[0., 0., 1., 1.], [.05, 1., 1., 1.], [1.05, 1., 1., 1.]])
        flags = np.zeros((3, 5)); flags[0, 1] = 1; flags[1:, 2] = 1; flags[:2, 4] = 1
        known = np.full((3, 4), -1.); known[0] = r[0]
        empty = np.empty((0, 3)); areas = np.ones(3)
        result, diagnostics = joint.refine(r, areas, flags, known, empty, empty, np.empty((0, 2)), .8)
        result = np.array(result)
        self.assertTrue(joint.valid_layout(result, areas, flags, known))
        np.testing.assert_array_equal(result[0], known[0])
        np.testing.assert_array_equal(result[1, 2:], result[2, 2:])
        self.assertLessEqual(diagnostics['quality_multiplier_bound'], 1.)

    def test_expired_search_preserves_input_exactly(self):
        r = np.array([[3., 4., 1., 1.], [4., 4., 1., 1.]])
        empty = np.empty((0, 3)); flags = np.zeros((2, 5)); known = np.full((2, 4), -1.)
        result, d = joint.refine(r, np.ones(2), flags, known, empty, empty, np.empty((0, 2)), 0.)
        np.testing.assert_array_equal(result, r); self.assertEqual(d['accepted'], 0)

    def test_expired_neural_candidate_preserves_original_layout(self):
        r = np.array([[0., 0., 1., 1.], [1., 0., 1., 1.]])
        raw = np.array([[.2, .2, 1., 1.], [.2, .2, 1., 1.]])
        empty = np.empty((0, 3)); flags = np.zeros((2, 5)); known = np.full((2, 4), -1.)
        result, d = neural.propose_neural(raw, r, np.ones(2), flags, known, np.zeros((2, 2, 4)),
                         np.zeros((2, 2)), empty, empty, np.empty((0, 2)), 0.)
        np.testing.assert_array_equal(result, r); self.assertEqual(d['accepted'], 0)

    def test_disabled_multistart_preserves_complete_original_result(self):
        r = np.array([[0., 0., 1., 1.], [1., 0., 1., 1.]])
        raw = np.array([[.2, .2, 1., 1.], [.2, .2, 1., 1.]])
        empty = np.empty((0, 3)); flags = np.zeros((2, 5)); known = np.full((2, 4), -1.)
        result, d = multi.search_extra(raw, r, np.ones(2), flags, known, np.zeros((2, 2, 4)),
                         np.zeros((2, 2)), empty, empty, np.empty((0, 2)), False)
        np.testing.assert_array_equal(result, r)
        self.assertFalse(d['triggered']); self.assertEqual(d['accepted'], 0)

    def test_conic_qp_reads_list_solution_and_closes_boundary_gap(self):
        r = np.array([[0., 0., 1., 1.], [.02, 1., 1., 1.]])
        flags = np.zeros((2, 5)); flags[0, 1] = 1; flags[:, 4] = 1
        empty = np.empty((0, 3)); out, d = accurate.polish(r, np.ones(2), flags, r, empty, empty, np.empty((0, 2)), .1)
        self.assertTrue(joint.valid_layout(np.array(out), np.ones(2), flags, r))
        self.assertEqual(d['final_primitives'][2], 0)
        self.assertGreater(d['accepted'], 0)
        np.testing.assert_array_equal(out[0], r[0])

    def test_trained_reference_proxy_respects_physical_scaling(self):
        r = np.array([[.1, .2, 1., 1.], [1.3, .3, 2., 2.], [.4, 2.8, 1.5, 1.5]])
        areas = r[:, 2:].prod(-1); flags = np.zeros((3, 5))
        b = np.array([[0., 1., 2.], [1., 2., 1.]])
        p = np.array([[0., 0., 1.], [1., 2., .3]]); pins = np.array([[0., 1.], [4., 5.]])
        w, a = proxy.references(r, areas, flags, b, p, pins, guided.CALIBRATION)
        ww, aa = proxy.references(r*2.5, areas*2.5**2, flags, b, p, pins*2.5, guided.CALIBRATION)
        self.assertAlmostEqual(ww/w, 2.5, places=9)
        self.assertAlmostEqual(aa/a, 2.5**2, places=9)
        self.assertGreaterEqual(a, areas.sum())

    def test_proxy_requires_original_neural_geometry(self):
        empty = np.empty((0, 3)); r = np.array([[0., 0., 1., 1.]])
        with self.assertRaisesRegex(ValueError, 'original Transformer'):
            guided.refine(r, np.ones(1), np.zeros((1, 5)), np.full((1, 4), -1.), empty, empty, np.empty((0, 2)), 0.)


if __name__ == '__main__': unittest.main()
