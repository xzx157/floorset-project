"""Contracts for real sizing probes inside archive generation."""

import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import (
    synthetic_case,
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
from project.ml.layout_refinement.experiments.versions.v043_action_attention_refinement.policy import (
    ActionAttentionPolicy,
)
from project.ml.layout_refinement.experiments.versions.v043_action_attention_refinement.search import (
    GARLConfig,
)
from project.ml.layout_refinement.experiments.versions.v046_sizing_probe_archive.search import (
    SizingProbeArchiveGARefiner,
)


class Reference:
    def predict(self, value):
        return np.tile([np.log(.8), 0.], (len(np.atleast_2d(value)), 1))


class SizingProbeArchiveTests(unittest.TestCase):
    def test_refiner_accounts_probe_and_returns_legal_layout(self):
        problem, initial = synthetic_case(9, 173)
        policy = ActionAttentionPolicy(len(FEATURE_NAMES), hidden=16, layers=1)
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
        refiner = SizingProbeArchiveGARefiner(
            policy,
            Reference(),
            config,
            trajectories=2,
            allow_regression_steps=1,
            probe_budget=1,
            geometry_config=SearchConfig(size_trials=2),
            annealing=AnnealingConfig(proposals=8, lp_trials=2),
            use_rl=True,
            rng_seed=14,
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
                seed=14,
            ),
        )
        self.assertIn(result.status, ("completed", "budget_exhausted"))
        self.assertEqual(tuple(result.layout.shape), (9, 4))
        self.assertTrue(np.isfinite(result.layout).all())
        self.assertEqual(result.diagnostics["phase"], "sizing_probe_diverse_archive")
        self.assertLessEqual(len(result.diagnostics["sizing_probes"]), 1)
        self.assertGreaterEqual(result.sizing_evaluations, len(result.diagnostics["sizing_probes"]))


if __name__ == "__main__":
    unittest.main()
