"""Check optimized kernels against scalar geometry and polygon-union behavior."""

from importlib import import_module
import unittest

import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

PACKAGE = 'project.ml.initial_placement.experiments.versions.'
old = import_module(PACKAGE+'v003_transformer.legalize')
fast = import_module(PACKAGE+'v004_compact.kernels')


class FastKernelTests(unittest.TestCase):
    def test_exact_component_counts_match_polygon_union(self):
        for offset in [0., 1., 1.+1e-12, 1.-1e-12]:
            for y in [0., 1., 2.]:
                r = np.array([[0., 0., 1., 1.], [offset, y, 1., 1.]])
                union = unary_union([box(*a[:2], *(a[:2]+a[2:])) for a in r])
                count = len(union.geoms) if union.geom_type == 'MultiPolygon' else 1
                self.assertEqual(fast.group_components(r), count)

    def test_cached_quality_matches_scalar_quality(self):
        rng = np.random.default_rng(9)
        for _ in range(40):
            n = 12
            r = np.c_[rng.integers(-4, 5, (n, 2)), rng.integers(1, 4, (n, 2))].astype(float)
            flags = np.zeros((n, 5))
            flags[:, 2:4] = rng.integers(0, 3, (n, 2))
            flags[:, 4] = rng.choice([0, 1, 2, 4, 8, 5, 6, 9, 10], n)
            edges = np.c_[rng.integers(0, n, (20, 2)), rng.random(20)]
            pin_edges = np.array([[0., 2., 1.], [1., 3., 2.]])
            pins = np.array([[0., 0.], [1., 2.]])
            areas = r[:, 2:].prod(-1)
            expected = old.input_quality(r, areas, flags, edges, pin_edges, pins, 10.)
            actual = fast.LayoutQuality(areas, flags, edges, pin_edges, pins, 10.).evaluate(r)
            np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)

    def test_vectorized_scanline_preserves_geometry_and_scalar_choices(self):
        rng = np.random.default_rng(13)
        for n in [3, 8, 21]:
            for _ in range(4):
                r = np.c_[rng.random((n, 2)), rng.random((n, 2))*.3+.1]
                flags = np.zeros((n, 5))
                flags[0, 1] = 1
                flags[:, 3] = rng.integers(0, 4, n)
                expected, actual = old.greedy(r, flags), fast.greedy(r, flags)
                np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-14)
                self.assertFalse(old.collisions(actual))
                np.testing.assert_array_equal(actual[:, 2:], r[:, 2:])
                np.testing.assert_array_equal(actual[0], r[0])

    def test_batched_direction_selection_matches_scalar(self):
        rng = np.random.default_rng(7)
        for _ in range(30):
            n = 8
            r = rng.random((n, 4))+.1
            flags = np.zeros((n, 5))
            flags[:, 4] = rng.choice([0, 1, 2, 4, 8, 5, 6, 9, 10], n)
            directions = rng.normal(size=(n, n, 4))
            for alternative, boundary, role in [(False, False, False), (True, False, False),
                                                 (False, True, False), (True, True, True)]:
                expected = []
                failed = False
                for i in range(n):
                    for j in range(i+1, n):
                        a, b = r[i], r[j]
                        gaps = np.array([b[0]-a[0]-a[2], a[0]-b[0]-b[2],
                                         b[1]-a[1]-a[3], a[1]-b[1]-b[3]])
                        scores = gaps if gaps.max() >= 0 or alternative else gaps+.03*(directions[i,j]-directions[i,j].max())
                        if boundary:
                            choice = old.boundary_separation(scores, int(flags[i,4]), int(flags[j,4])) if role else None
                            if role and choice is None:
                                failed = True
                            scores = old.boundary_compatible_scores(scores, int(flags[i,4]), int(flags[j,4]))
                        if not np.isfinite(scores).any():
                            failed = True
                        if not (boundary and role):
                            choice = int(scores.argmax())
                        expected.append(choice)
                actual = fast.separation_pairs(r, flags, directions, alternative, boundary, role)
                if failed:
                    self.assertIsNone(actual)
                else:
                    np.testing.assert_array_equal(actual[2], expected)

    def test_active_set_compaction_preserves_hard_constraints(self):
        compact = import_module(PACKAGE+'v004_compact.compact').compact
        r = np.array([[0., 0., 1., 1.], [4., 0., 1., 1.], [8., 0., 1., 1.]])
        areas = np.ones(3)
        flags = np.zeros((3, 5))
        flags[0, 1] = 1
        flags[0, 4] = 1
        edges = np.array([[0., 1., 1.], [1., 2., 1.]])
        quality = fast.LayoutQuality(areas, flags, edges, np.empty((0, 3)), np.empty((0, 2)), 8.)
        result, score, accepted = compact(r, flags, quality,
            lambda a: old.valid_layout(a, areas, flags, r), lambda a: old.emitted_geometry(a, flags, r))
        self.assertTrue(old.valid_layout(result, areas, flags, r))
        self.assertGreater(accepted, 0)
        self.assertLess(score, quality(r))
        np.testing.assert_array_equal(result[0], r[0])
        np.testing.assert_array_equal(result[:, 2:], r[:, 2:])


if __name__ == '__main__':
    unittest.main()
