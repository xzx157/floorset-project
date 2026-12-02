"""Contracts for the larger GroupFlow-start comparison."""

from pathlib import Path
import unittest

from project.ml.layout_refinement.experiments.versions.v034_groupflow_scale.audit_p0o import (
    aggregate,
)


class GroupFlowScaleContracts(unittest.TestCase):
    def test_aggregate_compares_every_method_to_groupflow(self):
        rows = [
            dict(
                blocks=40,
                groupflow=4.5,
                fixed_sizing=4.4,
                topology_raw=4.2,
                q_limited=4.1,
                feasible={key: True for key in (
                    "groupflow", "fixed_sizing", "topology_raw", "q_limited"
                )},
                lp_calls=dict(groupflow=0, fixed_sizing=28, topology_raw=28, q_limited=28),
            ),
            dict(
                blocks=60,
                groupflow=5.0,
                fixed_sizing=4.8,
                topology_raw=4.5,
                q_limited=4.6,
                feasible={key: True for key in (
                    "groupflow", "fixed_sizing", "topology_raw", "q_limited"
                )},
                lp_calls=dict(groupflow=0, fixed_sizing=28, topology_raw=28, q_limited=28),
            ),
        ]
        result = aggregate(rows)
        self.assertEqual(result["topology_raw"]["wins_vs_groupflow"], 2)
        self.assertEqual(result["q_limited"]["losses_vs_topology_raw"], 1)
        self.assertEqual(result["lp_calls"]["topology_raw"], [28])

    def test_v034_source_records_groupflow_benchmark(self):
        root = Path(__file__).resolve().parents[1] / (
            "ml/layout_refinement/experiments/versions/v034_groupflow_scale"
        )
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertIn("GroupFlowCases", text)


if __name__ == "__main__":
    unittest.main()
