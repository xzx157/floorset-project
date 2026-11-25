"""Contracts for real-sizing finalist supervision and finalist selection."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import (
    synthetic_case,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import (
    ECBL,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import (
    SearchConfig,
)
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig,
)
from project.ml.layout_refinement.experiments.versions.v012_budgeted_guided.search import (
    GuidedSearchBudget,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.features import (
    FEATURE_NAMES,
)
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.hypergraph import (
    HyperGraph,
)
from project.ml.layout_refinement.experiments.versions.v043_action_attention_refinement.policy import (
    ActionAttentionPolicy,
)
from project.ml.layout_refinement.experiments.versions.v044_finalist_selector.selector import (
    FinalistSelector,
)
from project.ml.layout_refinement.experiments.versions.v044_finalist_selector.search import (
    FinalistSelectorGARefiner,
)
from project.ml.layout_refinement.experiments.versions.v043_action_attention_refinement.search import (
    GARLConfig,
)


class Reference:
    def predict(self, value):
        return np.tile([np.log(.8), 0.], (len(np.atleast_2d(value)), 1))


class FinalistSelectorTests(unittest.TestCase):
    def test_selector_scores_variable_candidates_and_round_trips(self):
        problem, initial = synthetic_case(10, 151)
        topology = ECBL.from_layout(initial.layout, extend_factor=2.)
        graph = HyperGraph.from_problem(problem)
        selector = FinalistSelector(len(FEATURE_NAMES), hidden=16, layers=1)
        for count in (1, 2):
            scores = selector.score_candidates(
                graph,
                problem,
                initial.layout,
                topology,
                [initial.layout] * count,
                [topology] * count,
                [1.0 + .1 * index for index in range(count)],
                1.5,
            )
            self.assertEqual(tuple(scores.shape), (count,))
            self.assertTrue(torch.isfinite(scores).all())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selector.pt"
            selector.save(path)
            loaded = FinalistSelector.load(path)
            self.assertEqual(loaded.format, selector.format)

    def test_action_policy_initializes_selector(self):
        problem, initial = synthetic_case(9, 157)
        topology = ECBL.from_layout(initial.layout, extend_factor=2.)
        policy = ActionAttentionPolicy(len(FEATURE_NAMES), hidden=16, layers=1)
        with tempfile.TemporaryDirectory() as directory:
            policy_path = Path(directory) / "policy.pt"
            policy.save(policy_path)
            selector = FinalistSelector.from_action_policy(policy_path)
        scores = selector.score_candidates(
            HyperGraph.from_problem(problem),
            problem,
            initial.layout,
            topology,
            [initial.layout],
            [topology],
            [1.],
            1.,
        )
        self.assertTrue(torch.isfinite(scores).all())
        self.assertIn("selector_initialization", selector.metadata)

    def test_selector_is_a_raw_baseline_plus_sizing_correction(self):
        selector = FinalistSelector(len(FEATURE_NAMES), hidden=16, layers=1)
        with torch.no_grad():
            selector.quality_head[-1].weight.zero_()
            selector.quality_head[-1].bias.zero_()
        scores = selector.score_embeddings(
            torch.zeros((1, 16)),
            torch.zeros((2, 16)),
            [1.0, 2.0],
            1.0,
        )
        self.assertTrue(
            torch.allclose(
                scores,
                torch.tensor([0.0, np.log(2.0)], dtype=torch.float32),
            )
        )


class FinalistSelectorSearchTests(unittest.TestCase):
    def test_refiner_returns_legal_layout_with_selector(self):
        problem, initial = synthetic_case(9, 163)
        topology = ECBL.from_layout(initial.layout, extend_factor=2.)
        policy = ActionAttentionPolicy(len(FEATURE_NAMES), hidden=16, layers=1)
        selector = FinalistSelector(len(FEATURE_NAMES), hidden=16, layers=1)
        config = GARLConfig(
            population_size=5,
            elite_count=2,
            generations=2,
            max_raw_evaluations=20,
            seed_fast_scores=8,
            candidate_pool=6,
            rl_children=1,
            rl_steps=2,
            finalists=2,
            rl_population=False,
        )
        refiner = FinalistSelectorGARefiner(
            policy,
            Reference(),
            config,
            selector=selector,
            raw_slots=1,
            selector_slots=1,
            geometry_config=SearchConfig(size_trials=2),
            annealing=AnnealingConfig(proposals=8, lp_trials=2),
            use_rl=False,
            rng_seed=10,
        )
        result = refiner.refine(
            problem,
            initial,
            GuidedSearchBudget(
                max_fast_scores=32,
                max_geometry_calls=6,
                max_sizing_evaluations=3,
                max_seconds=20.,
                geometry_max_seconds=2.,
                seed=10,
            ),
        )
        self.assertIn(result.status, ("completed", "budget_exhausted"))
        self.assertEqual(tuple(result.layout.shape), (9, 4))
        self.assertTrue(np.isfinite(result.layout).all())
        self.assertEqual(
            result.diagnostics["phase"],
            "sizing_labeled_finalist_selection",
        )
        self.assertEqual(
            result.diagnostics["finalist_selection"]["mode"],
            "raw_plus_sizing_selector",
        )


if __name__ == "__main__":
    unittest.main()
