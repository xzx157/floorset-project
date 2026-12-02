from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from project.ml.initial_placement.experiments.versions.v020_refined_reference.kernels import LayoutQuality
from project.ml.initial_placement.experiments.versions.v020_refined_reference.polish import polish as legacy_polish
from project.ml.initial_placement.experiments.versions.v044_shared_geometry_budget import geometry, polish
from project.ml.initial_placement.experiments.versions.v045_measured_geometry_budget import geometry as progressive
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import CalibratedObjective
from project.ml.layout_refinement.experiments.versions.v057_shared_geometry_budget import search
from project.ml.layout_refinement.geometry import ProblemInput, check_layout


class SharedGeometryBudgetTest(unittest.TestCase):
    def setUp(self):
        self.layout = np.array([[0., 0., 1., 1.], [2., 0., 1., 1.],
                                [0., 2., 1., 1.], [2., 2., 1., 1.]])
        flags = np.zeros((4, 5), dtype=int)
        flags[0, [0, 1, 4]] = [1, 1, 9]
        flags[1:3, 3] = 1
        self.problem = ProblemInput(4, np.ones(4), [[0, 1, 2.], [0, 2, 1.], [1, 3, 1.]],
                                    [[0, 3, 1.]], [[3., 4.]], flags, self.layout)
        p = self.problem
        self.quality = LayoutQuality(p.area_targets, p.constraints, p.b2b_connectivity, p.p2b_connectivity, p.pins_pos)

    def test_unlimited_position_pass_matches_archived_qp(self):
        p = self.problem
        expected, _ = legacy_polish(self.layout, p.area_targets, p.constraints, p.target_positions,
                                    p.b2b_connectivity, p.p2b_connectivity, p.pins_pos, 1.)
        actual, calls = polish.polish(p, self.layout, self.quality, float("inf"))
        self.assertGreater(calls, 0)
        self.assertLessEqual(calls, 4)
        np.testing.assert_allclose(actual, expected, rtol=0., atol=2. ** -24)
        self.assertTrue(check_layout(p, actual).is_feasible)

    def test_expired_position_pass_skips_solver(self):
        with patch.object(polish.clarabel, "DefaultSolver", side_effect=AssertionError("expired solver call")):
            layout, calls = polish.polish(self.problem, self.layout, self.quality, 0.)
        self.assertEqual(calls, 0)
        np.testing.assert_array_equal(layout, self.layout)

    def test_late_shape_keeps_previous_legal_qp_layout(self):
        clock = SimpleNamespace(now=0.)
        compact = self.layout.copy()
        compact[:, :2] /= 2.

        def late_shape(*args, **kwargs):
            clock.now = 1.1
            return self.layout.tolist(), {}

        with (
            patch.object(geometry, "time", SimpleNamespace(perf_counter=lambda: clock.now)),
            patch.object(geometry, "polish", return_value=(compact, 1)),
            patch.object(geometry, "refine_shapes", side_effect=late_shape),
        ):
            actual, work = geometry.refine_a(
                self.problem, self.layout, self.layout, self.quality, 1., .1, .5,
            )
        np.testing.assert_array_equal(actual, compact)
        self.assertEqual(work["shape_late"], 1)

    def test_shared_screen_is_charged_and_raw_one_only_uses_first_candidate(self):
        clock = SimpleNamespace(now=0.)
        compact = self.layout.copy()
        compact[:, :2] /= 2.
        objective = CalibratedObjective(self.problem, references=(1., 1.))
        screened = search.Screening((compact, self.layout), objective, {
            "expansions": 2, "fast_scores": 5, "topology_trials": 8,
            "encoding_error": None, "topology_seconds": .2,
        })
        deadlines = []

        def timed_geometry(problem, layout, neural, quality, deadline, polish_fraction, shape_cap):
            deadlines.append(deadline)
            clock.now = deadline - .01
            return layout, {"a_calls": 1}

        with (
            patch.object(search, "time", SimpleNamespace(perf_counter=lambda: clock.now)),
            patch.object(search, "screen", side_effect=AssertionError("shared search ran twice")),
            patch.object(search, "refine_a", side_effect=timed_geometry),
        ):
            layout, work = search.refine(self.problem, self.layout, self.layout, None,
                                         search.BudgetPlan(.25, .025), "raw_one", screened=screened)
        np.testing.assert_allclose(deadlines, [.4, .8])
        np.testing.assert_array_equal(layout, compact)
        self.assertEqual(work["a_calls"], 2)
        self.assertAlmostEqual(work["refine_seconds"], .99)
        self.assertTrue(work["replaced_root"])

    def test_late_shape_mode_preserves_an_earlier_accepted_mode(self):
        clock = SimpleNamespace(now=0.)
        compact = self.layout.copy()
        compact[:, :2] /= 2.

        def candidates(*args, **kwargs):
            if clock.now == 0.:
                clock.now = .4
                return [compact / 2.], {}
            clock.now = 1.1
            return [self.layout / 2.], {}

        with (
            patch.object(progressive, "time", SimpleNamespace(perf_counter=lambda: clock.now)),
            patch.object(progressive, "neighborhood", side_effect=candidates),
        ):
            actual, attempted, accepted = progressive.refine_shapes(
                self.problem, self.layout, self.layout, self.quality, 1.,
            )
        self.assertEqual((attempted, accepted), (2, 1))
        np.testing.assert_array_equal(actual, compact)


if __name__ == "__main__":
    unittest.main()
