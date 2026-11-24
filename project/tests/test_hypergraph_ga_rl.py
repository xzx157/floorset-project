"""Contracts for HyperGCN encoding, ECBL GA and hybrid refinement."""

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
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import (
    CalibratedObjective,
)
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.genome import (
    crossover_topologies,
    mutate_topology,
)
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.hypergraph import (
    HyperGraph,
    HypergraphPolicy,
)
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.search import (
    GARLConfig,
    HypergraphGARefiner,
)


class Reference:
    def predict(self, value):
        return np.tile([np.log(.8), 0.], (len(np.atleast_2d(value)), 1))


class HypergraphTests(unittest.TestCase):
    def test_hypergraph_incidence_and_policy_are_finite(self):
        problem, initial = synthetic_case(12, 97)
        graph = HyperGraph.from_problem(problem)
        policy = HypergraphPolicy(67, hidden=24, layers=2)
        features = np.zeros((3, 67), dtype=np.float32)
        logits = policy.score_actions(
            graph,
            initial.layout,
            [initial.layout, initial.layout, initial.layout],
            features,
            [0, 1, 2],
            [3, 4, 5],
            [0., 0., 0., 1., 0.],
        )
        self.assertEqual(graph.node_to_edge.shape, (12, graph.edge_to_node.shape[0]))
        self.assertEqual(graph.edge_to_node.shape, (graph.node_to_edge.shape[1], 12))
        self.assertEqual(tuple(logits.shape), (3,))
        self.assertTrue(torch.isfinite(logits).all())


class GenomeTests(unittest.TestCase):
    def setUp(self):
        self.problem, self.initial = synthetic_case(10, 101)
        self.objective = CalibratedObjective(self.problem, Reference())
        self.topology = ECBL.from_layout(self.initial.layout, extend_factor=2.)

    def test_mutation_and_crossover_produce_decodable_children(self):
        rng = np.random.default_rng(4)
        mutated = mutate_topology(
            self.problem,
            self.objective,
            self.topology,
            self.initial.layout[:, 2:],
            self.initial.layout[:, :2],
            rng,
            steps=2,
            greedy_probability=.5,
        )
        self.assertIsNotNone(mutated)
        first, _ = mutated
        second = self.topology
        crossed = crossover_topologies(
            self.problem,
            self.objective,
            first,
            second,
            self.initial.layout[:, 2:],
            self.initial.layout[:, :2],
            rng,
        )
        if crossed is not None:
            child, cost = crossed
            self.assertEqual(sorted(block for block in child.order if block < 10), list(range(10)))
            self.assertTrue(np.isfinite(cost))


class HybridSearchTests(unittest.TestCase):
    def test_ga_rl_returns_a_legal_layout_with_shared_sizing_budget(self):
        problem, initial = synthetic_case(9, 103)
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
            rng_seed=2,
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
                seed=2,
            ),
        )
        self.assertIn(result.status, ("completed", "budget_exhausted"))
        self.assertEqual(tuple(result.layout.shape), (9, 4))
        self.assertTrue(np.isfinite(result.layout).all())
        self.assertGreaterEqual(result.diagnostics["ga_evaluations"], 1)


if __name__ == "__main__":
    unittest.main()
