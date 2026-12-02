"""Contracts for the v037 fast-score budget comparison."""

import json
from pathlib import Path
import unittest

from project.ml.layout_refinement.experiments.versions.v037_fast_budget.audit_p0r import (
    aggregate,
)


class FastBudgetContracts(unittest.TestCase):
    def test_aggregate_uses_lowest_budget_as_baseline(self):
        rows = [
            dict(
                blocks=21,
                beam_256=2.0,
                beam_512=1.8,
                beam_1024=1.7,
                lp_calls={"beam_256": 28, "beam_512": 28, "beam_1024": 28},
                graph={
                    "beam_256": {"fast_scores": 256},
                    "beam_512": {"fast_scores": 512},
                    "beam_1024": {"fast_scores": 768},
                },
            ),
            dict(
                blocks=120,
                beam_256=5.0,
                beam_512=5.1,
                beam_1024=4.9,
                lp_calls={"beam_256": 28, "beam_512": 28, "beam_1024": 28},
                graph={
                    "beam_256": {"fast_scores": 256},
                    "beam_512": {"fast_scores": 512},
                    "beam_1024": {"fast_scores": 1024},
                },
            ),
        ]
        result = aggregate(rows, (1024, 256, 512))
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["baseline"], "beam_256")
        self.assertEqual(
            (
                result["beam_512"]["wins_vs_baseline"],
                result["beam_512"]["ties_vs_baseline"],
                result["beam_512"]["losses_vs_baseline"],
            ),
            (1, 0, 1),
        )
        self.assertEqual(result["beam_1024"]["observed_fast_scores"], [768, 1024])

    def test_v037_source_is_groupflow_free(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v037_fast_budget"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertIn("ReferenceGraphCases", text)
        self.assertIn("groupflow_used=False", text)
        self.assertIn("perturb_steps=int(case.perturb_steps)", text)
        self.assertNotIn("GroupFlowCases", text)
        self.assertNotIn("v005_groupflow_training", text)


if __name__ == "__main__":
    unittest.main()
