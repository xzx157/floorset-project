"""Contracts for local Actor finalist-slot allocation."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v026_local_multislot_actor.guide import (
    MultiSlotGuide,
)


@dataclass(eq=False)
class Node:
    raw: np.ndarray
    raw_cost: float
    prior: float
    depth: int
    topology: tuple


class LocalMultiSlotTests(unittest.TestCase):
    def _env(self):
        nodes = [
            Node(
                raw=np.array([[index, 0., 1., 1.]]),
                raw_cost=float(index),
                prior=-float(index),
                depth=1,
                topology=("n", index),
            )
            for index in range(12)
        ]
        return SimpleNamespace(root=object(), cache={node.topology: node for node in nodes}), nodes

    def test_slot_count_reduces_raw_reservation(self):
        for slots in (1, 2, 3):
            guide = object.__new__(MultiSlotGuide)
            guide.actor_slots = slots
            guide.actor_window = 8
            env, _ = self._env()
            selected = guide._shortlist(env, 6)
            self.assertEqual(len(selected), 6)
            raw_count = 6 - slots
            self.assertEqual(
                {node.topology for node in selected[:raw_count]},
                {("n", index) for index in range(raw_count)},
            )
            self.assertEqual(len({node.topology for node in selected}), 6)

    def test_v026_source_is_groupflow_free(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v026_local_multislot_actor"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("LazyGroupFlowCases", text)
        self.assertNotIn("v014_bounded_quality", text)


if __name__ == "__main__":
    unittest.main()
