"""Contracts for sizing-aware binary accept/reject policy and search."""

import unittest

import numpy as np
import torch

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
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.hypergraph import (
    HyperGraph,
)
from project.ml.layout_refinement.experiments.versions.v042_sizing_aware_accept_reject.policy import (
    AcceptRejectPolicy,
)
from project.ml.layout_refinement.experiments.versions.v042_sizing_aware_accept_reject.search import (
    GARLConfig,
    HypergraphGARefiner,
)


class Reference:
    def predict(self, value):
        return np.tile([np.log(.8), 0.], (len(np.atleast_2d(value)), 1))


class AcceptRejectPolicyTests(unittest.TestCase):
    def test_binary_policy_scores_and_forced_actions(self):
        problem, initial = synthetic_case(10, 113)
        graph = HyperGraph.from_problem(problem)
        policy = AcceptRejectPolicy(67, hidden=16, layers=1)
        features = np.zeros(67, dtype=np.float32)
        context = np.zeros(5, dtype=np.float32)
        logits, value = policy.binary_scores(
            graph,
            initial.layout,
            [initial.layout],
            features,
            0,
            1,
            context,
        )
        self.assertEqual(tuple(logits.shape), (1,))
        self.assertEqual(tuple(value.shape), (1,))
        self.assertTrue(torch.isfinite(logits).all())
        accept, _, _, _ = policy.act_binary(
            graph,
            initial.layout,
            initial.layout,
            features,
            0,
            1,
            context,
            forced_action=1,
        )
        reject, _, _, _ = policy.act_binary(
            graph,
            initial.layout,
            initial.layout,
            features,
            0,
            1,
            context,
            forced_action=0,
        )
        self.assertEqual((accept, reject), (1, 0))


class SizingAwareSearchTests(unittest.TestCase):
    def test_refiner_returns_legal_layout(self):
        problem, initial = synthetic_case(9, 127)
        policy = AcceptRejectPolicy(67, hidden=16, layers=1)
        config = GARLConfig(
            population_size=5,
            elite_count=2,
            generations=2,
            max_raw_evaluations=20,
            seed_fast_scores=8,
            candidate_pool=6,
            rl_children=1,
            accept_steps=2,
            proposal_pool=3,
            accept_threshold=0.,
            finalists=2,
            rl_population=True,
        )
        refiner = HypergraphGARefiner(
            policy,
            Reference(),
            config,
            geometry_config=SearchConfig(size_trials=2),
            annealing=AnnealingConfig(proposals=8, lp_trials=2),
            use_rl=True,
            rng_seed=6,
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
                seed=6,
            ),
        )
        self.assertIn(result.status, ("completed", "budget_exhausted"))
        self.assertEqual(tuple(result.layout.shape), (9, 4))
        self.assertTrue(np.isfinite(result.layout).all())


if __name__ == "__main__":
    unittest.main()
