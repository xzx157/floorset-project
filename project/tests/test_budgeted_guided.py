"""The v4 contract also holds when only a partial final sizing pass can fit."""

from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import patch

from project.tests import test_guided_topology as base_tests
from project.ml.layout_refinement.geometry import InputObjective, check_layout
from project.ml.layout_refinement.experiments.versions.v012_budgeted_guided import search
from project.ml.layout_refinement.experiments.versions.v012_budgeted_guided.search import (
    GuidedSearchBudget, GuidedSearchConfig, GuidedTopologyRefiner,
)


class BudgetedSearchTests(base_tests.SearchTests):
    search_module = search

    def runner(self, config=None):
        config = GuidedSearchConfig(**asdict(self.config if config is None else config))
        return GuidedTopologyRefiner(self.policy, config, geometry_config=self.source_config,
                                     annealing=self.annealing)

    def test_remaining_time_starts_finalists_even_when_full_initial_pass_would_not_fit(self):
        clock, calls = [0.], []
        objective = InputObjective(self.problem)

        def evaluate(env, state, config, annealing, limit, deadline, per_call, seed):
            calls.append(clock[0])
            clock[0] += 6. if len(calls) == 1 else min(1., deadline - clock[0])
            return SimpleNamespace(layout=state.raw.copy(), cost=objective.measure(state.raw)[0],
                                   calls=1, lp_calls=1, trials=1, failure_reasons={})

        with patch.object(search, "time", SimpleNamespace(perf_counter=lambda: clock[0])), \
                patch.object(search, "evaluate_sizes", side_effect=evaluate):
            result = self.runner().refine(self.problem, self.initial, replace(self.budget, max_seconds=10.))
        self.assertGreater(len(calls), 1)
        self.assertEqual(calls[1], 6.)
        self.assertGreater(result.fast_scores, 8)
        self.assertTrue(check_layout(self.problem, result.layout).is_feasible)

    def test_minimum_remaining_time_validation(self):
        for value in (-1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                GuidedSearchConfig(min_finalist_seconds=value)
