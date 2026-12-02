"""Contracts for relational lookahead Q and global ECBL edits."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import (
    synthetic_case,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import (
    Decoder,
    ECBL,
)
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import (
    Policy,
)
from project.ml.layout_refinement.experiments.versions.v012_budgeted_guided.search import (
    GuidedSearchBudget,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.environment import (
    RelationalEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.features import (
    FEATURE_NAMES,
    lookahead_features,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.operators import (
    apply_action,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.q_model import (
    LookaheadQ,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.search import (
    RelationalLookaheadRefiner,
    RelationalSearchConfig,
)


class Reference:
    def predict(self, value):
        return np.tile([np.log(.8), 0.], (len(np.atleast_2d(value)), 1))


class RelationalOperatorTests(unittest.TestCase):
    def setUp(self):
        self.problem, self.initial = synthetic_case(12, 81)
        self.topology = ECBL.from_layout(self.initial.layout, extend_factor=2.)

    def test_relocate_changes_topology_and_can_decode_a_valid_neighbor(self):
        found = False
        for source in range(len(self.topology.order)):
            for destination in range(len(self.topology.order)):
                if source == destination:
                    continue
                action = ("relocate", source, destination)
                try:
                    proposal = apply_action(self.topology, action)
                    Decoder(proposal, self.problem).decode(
                        self.initial.layout[:, 2:],
                        self.initial.layout[:, :2],
                    )
                except Exception:
                    continue
                found = True
                self.assertEqual(proposal.order[destination], self.topology.order[source])
                self.assertEqual(proposal.block_count, self.topology.block_count)
                break
            if found:
                break
        self.assertTrue(found)

    def test_relational_features_are_finite_and_have_fixed_schema(self):
        env = RelationalEnvironment(
            self.problem,
            self.initial.layout,
            2.,
            Reference(),
            feature_period=8,
        )
        nodes, _ = env.candidates(
            env.root,
            24,
            8,
            1024,
            64,
            np.random.default_rng(3),
            lambda: False,
        )
        self.assertTrue(nodes)
        features = lookahead_features(
            env.root,
            nodes,
            Policy(seed=2),
            initial_raw=env.root.raw_cost,
            best_raw_so_far=env.root.raw_cost,
            step=0,
            steps=8,
            max_depth=128,
        )
        self.assertEqual(features.shape, (len(nodes), len(FEATURE_NAMES)))
        self.assertTrue(np.isfinite(features).all())

    def test_disabling_global_moves_preserves_the_stock_without_local_action_bug(self):
        env = RelationalEnvironment(
            self.problem,
            self.initial.layout,
            2.,
            Reference(),
            global_limit=0,
            global_every=10**9,
            random_global=0,
            feature_period=8,
        )
        nodes, _ = env.candidates(
            env.root,
            32,
            32,
            1024,
            64,
            np.random.default_rng(3),
            lambda: False,
        )
        self.assertTrue(nodes)
        self.assertGreater(env.counts["fast_scores"], 0)
        self.assertFalse(
            {"global_swap", "global_relocate"} & set(env.sources)
        )


class QModelTests(unittest.TestCase):
    def test_ensemble_trains_saves_and_loads_without_overwrite(self):
        feature_names = len(FEATURE_NAMES)
        base = np.zeros(feature_names)
        features = [
            (base + np.arange(feature_names) * 1e-3).tolist(),
            (base + np.arange(feature_names) * 2e-3).tolist(),
        ]
        row = dict(
            features=features,
            chosen=0,
            target=2.,
            menu_rewards=[2., .5],
            menu_targets=[2., .5],
        )
        validation = dict(row)
        model = LookaheadQ.fit(
            [row, {**row, "target": 1.5, "feature": []}],
            [validation],
            ensemble=1,
            epochs=2,
            batch_size=2,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "q.pt"
            model.save(path)
            loaded = LookaheadQ.load(path)
            mean, spread = loaded.score(np.atleast_2d(base))
            self.assertEqual(mean.shape, (1,))
            self.assertGreaterEqual(float(spread[0]), 0.)
            with self.assertRaises(ValueError):
                loaded.save(path)


class RefinerContractTests(unittest.TestCase):
    def test_zero_budget_returns_independent_initial(self):
        problem, initial = synthetic_case(8, 83)
        refiner = RelationalLookaheadRefiner(
            Policy(seed=4),
            Reference(),
            config=RelationalSearchConfig(
                raw_finalists=6,
                post_finalists=0,
                q_finalists=0,
                q_children=0,
                q_frontier_slots=0,
            ),
        )
        result = refiner.refine(
            problem,
            initial,
            GuidedSearchBudget(max_seconds=0.),
        )
        np.testing.assert_array_equal(result.layout, initial.layout)
        self.assertFalse(result.layout is initial.layout)

    def test_finalist_allocation_rejects_missing_q_model(self):
        with self.assertRaises(ValueError):
            RelationalLookaheadRefiner(
                Policy(seed=4),
                Reference(),
                config=RelationalSearchConfig(
                    raw_finalists=5,
                    post_finalists=0,
                    q_finalists=1,
                ),
            )


if __name__ == "__main__":
    unittest.main()
