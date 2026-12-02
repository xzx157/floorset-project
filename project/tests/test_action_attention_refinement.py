"""Contracts for CBL state features and action-set attention refinement."""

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
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.operators import (
    action_blocks,
)
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.hypergraph import (
    HyperGraph,
    HypergraphPolicy,
)
from project.ml.layout_refinement.experiments.versions.v043_action_attention_refinement.cbl import (
    CBL_ACTION_FEATURES,
    CBL_FEATURES,
    cbl_action_features,
    cbl_node_features,
)
from project.ml.layout_refinement.experiments.versions.v043_action_attention_refinement.policy import (
    ActionAttentionPolicy,
)
from project.ml.layout_refinement.experiments.versions.v043_action_attention_refinement.search import (
    ActionAttentionGARefiner,
    GARLConfig,
)


class Reference:
    def predict(self, value):
        return np.tile([np.log(.8), 0.], (len(np.atleast_2d(value)), 1))


class CBLFeatureTests(unittest.TestCase):
    def test_node_and_action_features_are_complete_and_finite(self):
        problem, initial = synthetic_case(11, 131)
        topology = ECBL.from_layout(initial.layout, extend_factor=2.)
        node_features = cbl_node_features(topology, problem)
        self.assertEqual(
            node_features.shape,
            (problem.block_count, len(CBL_FEATURES)),
        )
        self.assertTrue(np.isfinite(node_features).all())
        action = topology.edits(problem)[0]
        first, second = action_blocks(topology, action)
        action_features = cbl_action_features(
            topology,
            problem,
            [first],
            [second],
        )
        self.assertEqual(
            action_features.shape,
            (1, len(CBL_ACTION_FEATURES)),
        )
        self.assertTrue(np.isfinite(action_features).all())


class ActionAttentionPolicyTests(unittest.TestCase):
    def test_variable_candidate_sets_are_scored_and_round_trip(self):
        problem, initial = synthetic_case(10, 137)
        topology = ECBL.from_layout(initial.layout, extend_factor=2.)
        graph = HyperGraph.from_problem(problem)
        policy = ActionAttentionPolicy(len(FEATURE_NAMES), hidden=16, layers=1)
        actions = topology.edits(problem)[:2]
        pairs = [action_blocks(topology, action) for action in actions]
        for count in (1, 2):
            layouts = [initial.layout for _ in range(count)]
            topologies = [topology for _ in range(count)]
            features = np.zeros((count, len(FEATURE_NAMES)), dtype=np.float32)
            logits, value = policy.score_actions(
                graph,
                problem,
                initial.layout,
                topology,
                layouts,
                topologies,
                features,
                [pair[0] for pair in pairs[:count]],
                [pair[1] for pair in pairs[:count]],
                np.zeros(5, dtype=np.float32),
            )
            self.assertEqual(tuple(logits.shape), (count,))
            self.assertEqual(tuple(value.shape), (1,))
            self.assertTrue(torch.isfinite(logits).all())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pt"
            policy.save(path)
            loaded = ActionAttentionPolicy.load(path)
            self.assertEqual(loaded.format, policy.format)
            self.assertEqual(loaded.action_features, len(FEATURE_NAMES))

    def test_parent_migration_keeps_compatible_graph_and_critic_weights(self):
        problem, initial = synthetic_case(8, 149)
        topology = ECBL.from_layout(initial.layout, extend_factor=2.)
        graph = HyperGraph.from_problem(problem)
        parent = HypergraphPolicy(len(FEATURE_NAMES), hidden=16, layers=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parent.pt"
            parent.save(path)
            policy = ActionAttentionPolicy.from_parent(path)
        action = topology.edits(problem)[0]
        first, second = action_blocks(topology, action)
        logits, _ = policy.score_actions(
            graph,
            problem,
            initial.layout,
            topology,
            [initial.layout],
            [topology],
            np.zeros((1, len(FEATURE_NAMES)), dtype=np.float32),
            [first],
            [second],
            np.zeros(5, dtype=np.float32),
        )
        self.assertTrue(torch.isfinite(logits).all())
        self.assertIn("action_attention_migration", policy.metadata)


class ActionAttentionSearchTests(unittest.TestCase):
    def test_refiner_returns_legal_layout(self):
        problem, initial = synthetic_case(9, 139)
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
            rl_population=True,
        )
        refiner = ActionAttentionGARefiner(
            policy,
            Reference(),
            config,
            geometry_config=SearchConfig(size_trials=2),
            annealing=AnnealingConfig(proposals=8, lp_trials=2),
            use_rl=True,
            rng_seed=8,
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
                seed=8,
            ),
        )
        self.assertIn(result.status, ("completed", "budget_exhausted"))
        self.assertEqual(tuple(result.layout.shape), (9, 4))
        self.assertTrue(np.isfinite(result.layout).all())
        self.assertEqual(
            result.diagnostics["phase"],
            "action_attention_ga_refinement",
        )


if __name__ == "__main__":
    unittest.main()
