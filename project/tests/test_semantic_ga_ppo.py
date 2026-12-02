"""Contracts for record-aware ECBL crossover and v041 hybrid search."""

import unittest

import numpy as np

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
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import (
    CalibratedObjective,
)
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.hypergraph import (
    HypergraphPolicy,
)
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.genome import (
    mutate_topology,
)
from project.ml.layout_refinement.experiments.versions.v041_semantic_ga_ppo.genome import (
    semantic_crossover_topologies,
)
from project.ml.layout_refinement.experiments.versions.v041_semantic_ga_ppo.search import (
    GARLConfig,
    HypergraphGARefiner,
)


class Reference:
    def predict(self, value):
        return np.tile([np.log(.8), 0.], (len(np.atleast_2d(value)), 1))


class SemanticCrossoverTests(unittest.TestCase):
    def test_record_crossover_preserves_block_permutation_and_decodes(self):
        problem, initial = synthetic_case(12, 107)
        objective = CalibratedObjective(problem, Reference())
        root = ECBL.from_layout(initial.layout, extend_factor=2.)
        rng = np.random.default_rng(7)
        first = mutate_topology(
            problem,
            objective,
            root,
            initial.layout[:, 2:],
            initial.layout[:, :2],
            rng,
            steps=2,
            greedy_probability=.2,
        )
        second = mutate_topology(
            problem,
            objective,
            root,
            initial.layout[:, 2:],
            initial.layout[:, :2],
            rng,
            steps=2,
            greedy_probability=.2,
        )
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        crossed = semantic_crossover_topologies(
            problem,
            objective,
            first[0],
            second[0],
            initial.layout[:, 2:],
            initial.layout[:, :2],
            rng,
        )
        self.assertIsNotNone(crossed)
        child, cost = crossed
        self.assertEqual(
            sorted(block for block in child.order if block < 12),
            list(range(12)),
        )
        self.assertEqual(len(child.order), len(child.direction))
        self.assertEqual(len(child.order), len(child.cover))
        self.assertTrue(np.isfinite(cost))


class SemanticHybridSearchTests(unittest.TestCase):
    def test_refiner_returns_legal_output(self):
        problem, initial = synthetic_case(9, 109)
        policy = HypergraphPolicy(67, hidden=16, layers=1)
        config = GARLConfig(
            population_size=5,
            elite_count=2,
            generations=2,
            max_raw_evaluations=20,
            seed_fast_scores=8,
            candidate_pool=6,
            rl_children=1,
            rl_steps=2,
            rl_raw_window=3,
            finalists=2,
        )
        refiner = HypergraphGARefiner(
            policy,
            Reference(),
            config,
            geometry_config=SearchConfig(size_trials=2),
            annealing=AnnealingConfig(proposals=8, lp_trials=2),
            use_rl=True,
            rng_seed=4,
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
                seed=4,
            ),
        )
        self.assertIn(result.status, ("completed", "budget_exhausted"))
        self.assertEqual(tuple(result.layout.shape), (9, 4))
        self.assertTrue(np.isfinite(result.layout).all())
        self.assertGreaterEqual(result.diagnostics["ga_evaluations"], 1)


if __name__ == "__main__":
    unittest.main()
