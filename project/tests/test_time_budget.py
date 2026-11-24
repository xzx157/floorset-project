"""Contracts for the v038 time-limited public search audit."""

import json
from pathlib import Path
import unittest

from project.ml.layout_refinement.experiments.versions.v038_time_budget.audit_p0s import (
    aggregate,
)


def _row(block, initial, values, times, fast, lp, reasons):
    row = dict(group=f"g{block}", blocks=block, initial=initial)
    for cap, value in zip((512, 1024), values):
        key = f"timed_{cap}"
        row[key] = dict(
            official_cost=value,
            feasible=True,
            wall_seconds=times[cap],
            fast_scores=fast[cap],
            lp_calls=lp[cap],
            sizing_evaluations=7 if block == 21 else 5,
            stop_reason=reasons[cap],
        )
    return row


class TimeBudgetContracts(unittest.TestCase):
    def test_aggregate_reports_cost_time_and_stop_reasons(self):
        rows = [
            _row(
                21,
                3.,
                (2.0, 1.8),
                {512: 4., 1024: 6.},
                {512: 500, 1024: 900},
                {512: 28, 1024: 28},
                {512: "max_fast_scores", 1024: "screening_time"},
            ),
            _row(
                120,
                5.,
                (4.0, 4.2),
                {512: 5., 1024: 8.},
                {512: 500, 1024: 1000},
                {512: 20, 1024: 24},
                {512: "max_fast_scores", 1024: "screening_time"},
            ),
        ]
        result = aggregate(rows, (1024, 512, 512))
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["baseline"], "timed_512")
        self.assertEqual(
            (
                result["timed_1024"]["wins_vs_baseline"],
                result["timed_1024"]["ties_vs_baseline"],
                result["timed_1024"]["losses_vs_baseline"],
            ),
            (1, 0, 1),
        )
        self.assertEqual(result["timed_1024"]["stop_reasons"]["screening_time"], 2)
        self.assertEqual(result["timed_512"]["completed_full_sizing"], 1)

    def test_v038_source_uses_public_refiner_without_groupflow(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v038_time_budget"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertIn("load_refiner", text)
        self.assertIn("GuidedSearchBudget", text)
        self.assertIn("max_seconds=args.max_seconds", text)
        self.assertIn("groupflow_used=False", text)
        self.assertNotIn("GroupFlowCases", text)


if __name__ == "__main__":
    unittest.main()
