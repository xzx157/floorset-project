import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from project.ml.initial_placement.experiments.versions.v046_uncapped_geometry import geometry
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.environment import CalibratedEnvironment
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import CalibratedObjective
from project.ml.layout_refinement.experiments.versions.v061_uncapped_topology import search
from project.ml.layout_refinement.experiments.versions.v062_wide_uncapped_topology.audit import finalists
from project.ml.layout_refinement.geometry import ProblemInput, check_layout


class UncappedTopologyTest(unittest.TestCase):
    def setUp(self):
        self.layout = np.array([[0., 0., 1., 1.], [2., 0., 1., 1.],
                                [0., 2., 1., 1.], [2., 2., 1., 1.]])
        self.problem = ProblemInput(4, np.ones(4), [[0, 1, 2.], [0, 2, 1.], [1, 3, 1.]],
                                    [], [], np.zeros((4, 5)), None)
        self.objective = CalibratedObjective(self.problem, references=(3., 4.))

    def test_full_geometry_removes_native_deadlines_and_attempts_all_shape_modes(self):
        solver = geometry.clarabel.DefaultSolver
        limits = []

        def probe(*args):
            settings = args[-1]
            limits.append((settings.time_limit, settings.max_iter))
            return solver(*args)

        with patch.object(geometry.clarabel, "DefaultSolver", side_effect=probe):
            output, work = geometry.full_a(self.problem, self.layout, self.layout)
        self.assertTrue(check_layout(self.problem, output).is_feasible)
        self.assertEqual(work["shape_modes"], 8)
        self.assertIn(80, {iterations for _, iterations in limits})
        self.assertIn(65, {iterations for _, iterations in limits})
        self.assertTrue(all(math.isinf(seconds) for seconds, _ in limits))

    def test_raw_beam_is_work_bounded_and_reuses_unmutated_encoding(self):
        base = CalibratedEnvironment(self.problem, self.layout, 2., None, objective=self.objective)
        first, stats = search._beam(base, self.layout, 8, 123, 2)
        second, repeated = search._beam(base, self.layout, 8, 123, 2)
        self.assertGreater(stats["fast_scores"], 0)
        self.assertLessEqual(stats["fast_scores"], 8)
        self.assertEqual(base.counts["fast_scores"], 0)
        self.assertEqual(stats["search_cache_sha256"], repeated["search_cache_sha256"])
        self.assertEqual([search.signature(x) for x in first], [search.signature(x) for x in second])

    def test_portfolio_shares_identical_a_and_guards_original(self):
        packed = self.layout.copy()
        packed[:, :2] /= 2.
        with patch.object(search, "full_a", side_effect=lambda p, x, n, q: (x, {
            "seconds": 0., "qp_calls": 0, "shape_modes": 8, "shape_accepts": 0,
        })) as geometry_a:
            pool = search.GeometryPool(self.problem, self.layout)
            base = pool.evaluate(self.layout)
            self.assertIs(base, pool.evaluate(self.layout.copy()))
            candidate = pool.evaluate(packed)
            self.assertIs(pool.guarded_choice(base, (candidate,), self.objective)[0], candidate)
            self.assertIs(pool.guarded_choice(candidate, (base,), self.objective)[0], candidate)
        self.assertEqual(geometry_a.call_count, 2)

    def test_wide_shortlist_keeps_raw_prefix_and_distinct_soft_priorities(self):
        problem = ProblemInput(1, [1.], [], [], [], np.zeros((1, 5)), None)
        cache = {}
        for i in range(23):
            features = np.ones(11)
            if i in (17, 18):
                features[9] = 0.
            if i in (21, 22):
                features[10] = 0.
            cache[i] = SimpleNamespace(raw=np.array([[float(i), 0., 1., 1.]]), raw_cost=float(i),
                                       depth=1, snapshot=SimpleNamespace(features=features))
        env = SimpleNamespace(problem=problem, cache=cache, root=cache[0])
        picked = finalists(env, env.root.raw)
        self.assertEqual([int(layout[0, 0]) for layout in picked],
                         [*range(1, 13), 17, 18, 21, 22])


if __name__ == "__main__":
    unittest.main()
