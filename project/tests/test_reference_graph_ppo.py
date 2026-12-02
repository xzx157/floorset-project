"""Contracts for reference-only graph PPO pretraining and P0 audit."""

from pathlib import Path
import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    DATA_ROOT,
    ReferenceGraphCases,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    load_reference_model,
    load_reference_policy,
    make_guide,
    topology_seed,
)


class ReferenceGraphContracts(unittest.TestCase):
    def test_reference_actor_is_migrated_without_groupflow_metadata(self):
        policy, digest = load_reference_policy()
        self.assertEqual(policy.format, "ecbl_ppo/v2")
        self.assertEqual(policy.metadata["initial_source"], "reference")
        self.assertEqual(len(digest), 64)
        self.assertNotIn("groupflow", str(policy.metadata).lower())

    def test_reference_guide_uses_no_post_quality_model(self):
        policy, _ = load_reference_policy()
        model = load_reference_model()
        guide = make_guide(policy, model)
        self.assertIsNone(guide.post_model)
        self.assertFalse(guide.config.use_prediction)
        self.assertTrue(guide.config.use_policy)

    def test_topology_seed_is_stable_and_topology_specific(self):
        first = topology_seed(17, ("a", 1))
        self.assertEqual(first, topology_seed(17, ("a", 1)))
        self.assertNotEqual(first, topology_seed(17, ("a", 2)))
        self.assertGreaterEqual(first, 0)
        self.assertLess(first, 2**31 - 1)

    def test_reference_case_is_perturbed_and_groupflow_free(self):
        cases = ReferenceGraphCases(
            DATA_ROOT,
            "validation",
            per_scale=1,
            scales=[21],
            perturb_steps=[1],
            sample_seed=7,
        )
        self.assertEqual(len(cases), 1)
        case = cases.case_at(0, np.random.default_rng(7))
        self.assertEqual(case.blocks, 21)
        self.assertGreaterEqual(case.perturbations, 1)
        self.assertEqual(case.initial.producer["version"], "floorset_lite_reference")
        self.assertFalse(cases.source["groupflow_used"])
        self.assertFalse(np.array_equal(case.initial.layout, case.reference_layout))

    def test_new_source_tree_does_not_reference_groupflow_pipeline(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v020_reference_graph_ppo"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("LazyGroupFlowCases", text)
        self.assertNotIn("v014_bounded_quality", text)
        self.assertNotIn("post_sizing", text)


if __name__ == "__main__":
    unittest.main()
