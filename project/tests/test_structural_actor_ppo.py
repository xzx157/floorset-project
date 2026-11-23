"""Contracts for v3 structural observations and marginal training reward."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    load_reference_policy,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.guide import (
    StructuralGuide,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    MENU_FEATURES,
    MOVE_FEATURES,
    Policy,
    marginal_reward,
)


class StructuralActorContracts(unittest.TestCase):
    def test_v2_migration_preserves_shared_columns_and_zero_extends_menu(self):
        parent, _ = load_reference_policy()
        policy = Policy.from_v2(parent)
        self.assertEqual(policy.format, "ecbl_ppo/v3")
        self.assertEqual(policy.parameters["actor_w"].shape, (45, 24))
        self.assertEqual(len(MOVE_FEATURES), 45)
        self.assertEqual(len(MENU_FEATURES), 9)
        for old_index in range(36):
            self.assertTrue(
                np.array_equal(
                    parent.parameters["actor_w"][old_index],
                    policy.parameters["actor_w"][old_index],
                )
            )
        self.assertFalse(np.any(policy.parameters["actor_w"][36:]))
        self.assertTrue(
            np.array_equal(parent.parameters["critic_w"], policy.parameters["critic_w"])
        )

    def test_v3_checkpoint_roundtrip(self):
        parent, _ = load_reference_policy()
        policy = Policy.from_v2(parent)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.npz"
            policy.save(path, {"groupflow_used": False, "initial_source": "reference"})
            loaded = Policy.load(path)
        for name, value in policy.parameters.items():
            self.assertTrue(np.array_equal(value, loaded.parameters[name]))
        self.assertEqual(loaded.format, "ecbl_ppo/v3")

    def test_marginal_reward_only_rewards_actor_over_raw(self):
        self.assertEqual(marginal_reward(2.0, 2.0), 0.0)
        self.assertGreater(marginal_reward(2.0, 1.8), 0.0)
        self.assertLess(marginal_reward(1.8, 2.0), 0.0)
        with self.assertRaises(ValueError):
            marginal_reward(0.0, 1.0)

    def test_raw_shortlist_protects_distinct_raw_geometry(self):
        guide = object.__new__(StructuralGuide)
        nodes = [
            SimpleNamespace(raw=np.array([[index, 0., 1., 1.]]), raw_cost=float(index), topology=("n", index))
            for index in range(8)
        ]
        duplicate = SimpleNamespace(raw=nodes[0].raw.copy(), raw_cost=-1.0, topology=("dup",))
        env = SimpleNamespace(root=object(), cache={node.topology: node for node in nodes + [duplicate]})
        selected = guide.raw_shortlist(env, 6)
        self.assertEqual(len(selected), 6)
        self.assertEqual(selected[0].raw_cost, -1.0)
        self.assertEqual(len({node.raw.tobytes() for node in selected}), 6)

    def test_v3_source_has_no_groupflow_or_post_model_import(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v022_structural_actor_ppo"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("LazyGroupFlowCases", text)
        self.assertNotIn("v014_bounded_quality", text)
        self.assertNotIn("post_sizing", text)


if __name__ == "__main__":
    unittest.main()
