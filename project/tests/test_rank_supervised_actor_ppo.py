"""Contracts for post-sizing pairwise/listwise Actor supervision."""

from pathlib import Path
import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
)
from project.ml.layout_refinement.experiments.versions.v023_rank_supervised_actor_ppo.labels import (
    select_label_indices,
)
from project.ml.layout_refinement.experiments.versions.v023_rank_supervised_actor_ppo.ranking import (
    RankingTrainer,
    actor_scores,
)


class RankSupervisedActorContracts(unittest.TestCase):
    def _menu(self):
        rng = np.random.default_rng(3)
        features = rng.normal(size=(6, 45))
        costs = np.asarray([2.0, 1.4, 2.2, 1.1, 1.8, 1.6])
        return dict(menu_id="synthetic", group="g", blocks=40, features=features, costs=costs)

    def test_pairwise_and_listwise_update_actor_but_not_critic(self):
        menu = self._menu()
        for mode in ("pairwise", "listwise", "both"):
            policy = Policy(seed=11, hidden=8)
            before_actor = policy.parameters["actor_w"].copy()
            before_critic = policy.parameters["critic_w"].copy()
            trainer = RankingTrainer(policy, mode=mode, rate=.01, seed=2)
            loss = trainer.epoch([menu, menu])
            self.assertTrue(np.isfinite(loss))
            self.assertFalse(np.array_equal(before_actor, policy.parameters["actor_w"]))
            self.assertTrue(np.array_equal(before_critic, policy.parameters["critic_w"]))

    def test_listwise_training_improves_synthetic_ranking(self):
        menu = self._menu()
        policy = Policy(seed=5, hidden=8)
        trainer = RankingTrainer(policy, mode="both", rate=.01, seed=5)
        initial_scores = actor_scores(policy, menu["features"])
        initial_regret = menu["costs"][np.argmax(initial_scores)] - menu["costs"].min()
        for _ in range(150):
            trainer.epoch([menu])
        final_scores = actor_scores(policy, menu["features"])
        final_regret = menu["costs"][np.argmax(final_scores)] - menu["costs"].min()
        self.assertLessEqual(final_regret, initial_regret + 1e-9)

    def test_label_selection_protects_raw_and_action_diversity(self):
        nodes = [
            type(
                "Node",
                (),
                {
                    "raw_cost": float(index),
                    "depth": index % 3,
                    "origin": ("guided_swap", "swap", "swap_fb", "turn", "grow", "shrink")[index % 6],
                },
            )()
            for index in range(24)
        ]
        selected = select_label_indices(nodes, 10, np.random.default_rng(1))
        self.assertEqual(len(selected), 10)
        self.assertIn(0, selected)
        self.assertGreaterEqual(len({nodes[index].origin for index in selected}), 5)
        self.assertGreaterEqual(len({nodes[index].depth for index in selected}), 3)

    def test_v023_source_is_groupflow_free(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v023_rank_supervised_actor_ppo"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("LazyGroupFlowCases", text)
        self.assertNotIn("v014_bounded_quality", text)
        self.assertNotIn("post_sizing_model", text)


if __name__ == "__main__":
    unittest.main()
