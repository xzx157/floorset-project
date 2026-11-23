"""Contracts for coverage-oriented graph search and stronger Actor control."""

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v021_coverage_graph_ppo.coverage import (
    CoverageGuide,
    CoverageSearchConfig,
    coverage_nodes,
)


class CoverageGraphContracts(unittest.TestCase):
    def test_strong_control_and_equal_lp_budget(self):
        config = CoverageSearchConfig()
        self.assertFalse(config.use_prediction)
        self.assertEqual(config.policy_children, 4)
        self.assertEqual(config.policy_expand_every, 2)
        self.assertEqual(config.policy_frontier_count, 32)
        self.assertEqual(config.actor_shortlist, 2)
        self.assertEqual(
            config.coverage_window * config.screen_lp
            + config.coverage_finalists * config.finalist_lp,
            24,
        )

    def test_coverage_window_protects_raw_and_covers_sources_depths(self):
        root = object()
        nodes = []
        cache = {}
        for index in range(48):
            node = SimpleNamespace(
                raw=np.array([[index, index * 2.0, 1.0, 1.0]]),
                raw_cost=float(100 - index),
                depth=index % 5,
                origin=("guided_swap", "swap", "swap_fb", "turn", "grow", "shrink")[index % 6],
                prior=(index % 9) / 8.0,
                topology=("topology", index),
            )
            nodes.append(node)
            cache[node.topology] = node
        env = SimpleNamespace(root=root, cache=cache)
        selected = coverage_nodes(env, 16, actor_count=2, seed=7)
        self.assertEqual(len(selected), 16)
        self.assertEqual(min(node.raw_cost for node in nodes), selected[0].raw_cost)
        signatures = {node.raw.tobytes() for node in selected}
        self.assertEqual(len(signatures), 16)
        self.assertGreaterEqual(len({node.origin for node in selected}), 5)
        self.assertGreaterEqual(len({node.depth for node in selected}), 4)

    def test_p0c_source_has_no_groupflow_or_post_model_import(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v021_coverage_graph_ppo"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("LazyGroupFlowCases", text)
        self.assertNotIn("v014_bounded_quality", text)
        self.assertNotIn("post_sizing", text)

    def test_strong_actor_children_and_frontier_allocations(self):
        guide = object.__new__(CoverageGuide)
        guide.config = CoverageSearchConfig(use_policy=True)
        candidates = [
            SimpleNamespace(raw_cost=float(index), prior=(47 - index) / 47.0, topology=("n", index))
            for index in range(48)
        ]
        children = guide._children(candidates)
        self.assertEqual(len(children), 8)
        self.assertEqual(
            {node.topology for node in children},
            {node.topology for node in candidates[:8]},
        )
        frontier = {
            ("f", index): SimpleNamespace(
                raw_cost=float(index),
                prior=(199 - index) / 199.0,
                topology=("f", index),
            )
            for index in range(200)
        }
        trimmed = guide._trim(frontier)
        self.assertEqual(len(trimmed), 128)
        self.assertEqual(len(set(trimmed)), 128)


if __name__ == "__main__":
    unittest.main()
