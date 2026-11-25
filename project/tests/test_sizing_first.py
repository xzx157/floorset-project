"""Checks for time and LP reservations in sizing-first inference."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import synthetic_case
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import SearchBudget
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import AnnealedEvaluation
from project.ml.layout_refinement.experiments.versions.v008_sizing_first import search


class SizingFirstTests(unittest.TestCase):
    def setUp(self):
        self.problem, self.initial = synthetic_case(8, 31)

    def run_fixture(self, sizing_seconds, *, budget=None, move_time=0.):
        clock = [0.]
        calls = []
        visited = []
        states = [SimpleNamespace(topology=SimpleNamespace(order=range(8), active_count=8))]
        policy = SimpleNamespace(choose=lambda *args: (0, 0., 0.))
        refiner = search.SizingFirstRefiner(policy)

        def choices(state, step, horizon, limit, rng, stop):
            visited.append(state)
            clock[0] += move_time
            states.append(SimpleNamespace(topology=states[0].topology))
            return None, None, [("edit", states[-1])]

        def evaluate(env, state, config, annealing, limit, deadline, per_call, seed):
            index = len(calls)
            calls.append((state, clock[0], limit, deadline, seed))
            clock[0] += sizing_seconds[index]
            return AnnealedEvaluation(layout=self.initial.layout.copy(), cost=1. + index,
                                     calls=limit, trials=517, lp_calls=limit)

        env = SimpleNamespace(initial=states[0], choices=choices)
        with patch.object(search, "TopologyEnvironment", return_value=env), \
                patch.object(search, "time", SimpleNamespace(perf_counter=lambda: clock[0])), \
                patch.object(search, "evaluate_sizes", side_effect=evaluate):
            result = refiner.refine(self.problem, self.initial, budget or SearchBudget())
        return result, calls, visited

    def test_initial_gets_full_deadline_with_zero_topology_steps(self):
        result, calls, visited = self.run_fixture([2.], budget=SearchBudget(max_steps=0))
        self.assertEqual([(t, cap, deadline) for _, t, cap, deadline, _ in calls], [(0., 16, 10.)])
        self.assertEqual((result.steps, result.evaluations, result.lp_calls), (0, 1, 16))
        self.assertEqual(result.best_cost, 1.)
        self.assertFalse(visited)

    def test_insufficient_time_preserves_initial_sizing(self):
        result, calls, visited = self.run_fixture([6.])
        self.assertEqual(result.stop_reason, "insufficient_sizing_time")
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.best_cost, 1.)
        self.assertFalse(visited)

    def test_reserve_full_lp_profile_before_another_round(self):
        result, calls, visited = self.run_fixture([1.], budget=SearchBudget(max_geometry_calls=31))
        self.assertEqual(result.stop_reason, "insufficient_geometry_calls")
        self.assertEqual(result.lp_calls, 16)
        self.assertEqual(len(calls), 1)
        self.assertFalse(visited)

    def test_short_round_uses_remaining_time_and_keeps_initial_incumbent(self):
        result, calls, visited = self.run_fixture([3., 2.], move_time=3.)
        self.assertEqual((result.steps, result.episodes, result.evaluations), (1, 1, 2))
        self.assertEqual([c[1:] for c in calls], [(0., 16, 10., 0), (6., 16, 10., 1)])
        self.assertIs(visited[0], calls[0][0])
        self.assertIsNot(calls[1][0], calls[0][0])
        self.assertEqual(result.best_cost, 1.)
        last = result.diagnostics["sizing_passes"][-1]
        self.assertEqual((last["allotted_seconds"], last["reserved_seconds"]), (4., 3.))

    def test_move_overrun_does_not_start_an_undersized_evaluation(self):
        result, calls, visited = self.run_fixture([3.], move_time=5.)
        self.assertEqual(result.stop_reason, "insufficient_sizing_time")
        self.assertEqual((len(visited), len(calls), result.evaluations, result.steps), (1, 1, 1, 0))
        self.assertEqual(result.best_cost, 1.)


if __name__ == "__main__":
    unittest.main()
