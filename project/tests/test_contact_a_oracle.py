from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from project.ml.layout_refinement.experiments.versions.v050_residual_contacts.search import ContactSearch
from project.ml.layout_refinement.experiments.versions.v059_contact_a_oracle import collect, search
from project.ml.layout_refinement.experiments.versions.v060_contact_a_ranker.policy import Ranker
from project.ml.layout_refinement.geometry import ProblemInput


class ContactAOracleTest(unittest.TestCase):
    def test_targeted_repairs_use_distinct_contact_targets(self):
        expected = [(0, 2, ()), (1, 0, (3,))]
        with patch.object(ContactSearch, "targets", return_value=expected):
            self.assertEqual(search.TargetedRepair(None, "boundary").targets(None), expected[:1])
            self.assertEqual(search.TargetedRepair(None, "grouping").targets(None), expected[1:])
        before = SimpleNamespace(metrics=SimpleNamespace(boundary_misses=np.array([True]), grouping=1))
        after = SimpleNamespace(metrics=SimpleNamespace(boundary_misses=np.array([False]), grouping=1))
        self.assertTrue(search.TargetedRepair(None, "boundary").improves(before, after))
        self.assertFalse(search.TargetedRepair(None, "grouping").improves(before, after))

    def test_menu_cost_reduces_real_geometry_deadline(self):
        env = search.ContactEnvironment.__new__(search.ContactEnvironment)
        env.problem = ProblemInput(1, [1.], [], [], [], np.zeros((1, 5)), None)
        env.quality = None
        layout = np.array([[0., 0., 1., 1.]])
        state = SimpleNamespace(layout=layout)
        captured = []

        def refine(problem, before, neural, quality, deadline, ratio, shape_cap):
            captured.append(deadline)
            work = dict.fromkeys(search.GEOMETRY_FIELDS, 1)
            return before.copy(), work

        with (
            patch.object(search, "time", SimpleNamespace(perf_counter=lambda: 10.)),
            patch.object(search, "refine_a", side_effect=refine),
        ):
            result, stats = env.finish(state, layout, 1., .1, .25)
        np.testing.assert_array_equal(result, layout)
        self.assertEqual(captured, [10.75])
        self.assertEqual(stats["menu_seconds"], .25)

    def test_two_step_oracle_excludes_repeated_geometry_and_charges_menus(self):
        def state(x, energy):
            return SimpleNamespace(layout=np.array([[x, 0., 1., 1.]]), energy=energy)

        root, boundary, group, deeper = state(0., 3.), state(1., 2.), state(2., 1.), state(3., .5)
        initial = search.Menu({"boundary": boundary, "grouping": group}, .04, 5, {"boundary": 1, "grouping": 1})
        repeated = search.Menu({"grouping": group}, .02, 2, {"grouping": 1})
        unique = search.Menu({"boundary": deeper}, .03, 3, {"boundary": 1})
        final = {0.: 1.5, 1.: 1.4, 2.: 1.2, 3.: 1.1}

        def finish(start, neural, total, fraction, spent):
            return start.layout, {"seconds": total, "menu_seconds": spent, "a_calls": 1, "overrun_seconds": 0.}

        env = SimpleNamespace(root=root, setup_seconds=.01, menu=lambda source, *a: {
            0.: initial, 1.: repeated, 2.: unique,
        }[source.layout[0, 0]], finish=finish, features=lambda *a: np.zeros(len(search.FEATURES)))
        case = SimpleNamespace(problem=None, group="example", blocks=1)
        item = SimpleNamespace(case=case, layout=root.layout, neural=root.layout, layout_sha256="x", seconds=.1)
        with (
            patch.object(collect, "ContactEnvironment", return_value=env),
            patch.object(collect, "_has_targets", return_value=True),
            patch.object(collect, "full_a", return_value=(root.layout, {"refine_seconds": 1., "qp_seconds": .1})),
            patch.object(collect, "_metrics", side_effect=lambda _, layout: (final[layout[0, 0]], 0., 0., 0.)),
        ):
            row = collect.collect_case(item, None, 0)
        self.assertEqual(row["depth_two_unique"], ["grouping/boundary"])
        self.assertEqual(row["chosen"]["oracle_two"], "grouping/boundary")
        self.assertAlmostEqual(row["terminals"]["grouping/boundary"]["work"]["menu_seconds"], .08)

    def test_ranker_uses_only_candidate_features_and_supported_families(self):
        width = len(search.FEATURES)
        model = Ranker(np.zeros(width), np.ones(width), ((np.ones((width, 1)), np.zeros(1)),),
                       ("boundary",), .25)
        row = {
            "frontiers": {"root": {"choices": ["boundary", "grouping"]}},
            "terminals": {"boundary": {"features": [.05] * width}},
        }
        self.assertEqual(model.choose(row), "boundary")
        row["terminals"]["boundary"]["features"] = [0.] * width
        self.assertEqual(model.choose(row), "stop")


if __name__ == "__main__":
    unittest.main()
