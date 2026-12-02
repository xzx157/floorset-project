"""Run the frozen topology comparison through the official interface."""

import json
import os
from pathlib import Path
import time

from iccad2026_evaluate import FloorplanOptimizer
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import load_reference_model
from project.ml.layout_refinement.experiments.versions.v052_legalize_topology_geometry_ab.pipeline import (
    TransformerLegalizer,
)
from project.ml.layout_refinement.experiments.versions.v055_topology_a_q.policy import DispatchPolicy
from project.ml.layout_refinement.experiments.versions.v056_topology_rollout_q.policy import RolloutPolicy
from project.ml.layout_refinement.experiments.versions.v063_public_uncapped_topology.search import PRIMARY, compare
from project.ml.layout_refinement.geometry import ProblemInput
from project.scripts.experiment_store import checkpoint_paths


class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        started = time.perf_counter()
        folder = Path(__file__).resolve().parent
        checkpoints = checkpoint_paths(folder)
        self.legalizer = TransformerLegalizer(checkpoints["stage_one"])
        self.reference = load_reference_model(checkpoints["reference"])
        self.policies = {
            "q_raw": None,
            "q_v055": DispatchPolicy.load(checkpoints["topology_q_v055"]),
            "q_v056": RolloutPolicy.load(checkpoints["topology_q_v056"]),
        }
        self.initialization_seconds = time.perf_counter() - started
        path = os.environ.get("FLOORSET_UNCAPPED_TOPOLOGY_TRACE")
        self.trace = Path(path).resolve() if path and verbose else None
        if self.trace is not None:
            if not self.trace.is_relative_to(folder / "runs"):
                raise ValueError("topology trace must be inside this version's runs/")
            self.trace.parent.mkdir(parents=True, exist_ok=True)
            self.trace.touch(exist_ok=False)
        self.last_diagnostics = None

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        if not block_count:
            self.last_diagnostics = None
            return []
        started = time.perf_counter()
        inputs = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                  pins_pos, constraints, target_positions)
        initial = self.legalizer.solve(*inputs)
        problem = ProblemInput.from_solve(*inputs)
        handoff_seconds = time.perf_counter() - started
        result = compare(problem, initial.layout, initial.diagnostics["neural_rectangles"],
                         self.reference, self.policies)
        self.last_diagnostics = {
            "blocks": block_count, "legalizer_sha256": result.legalizer_sha256,
            "handoff_seconds": handoff_seconds, "initialization_seconds": self.initialization_seconds,
            "methods": result.methods, "searches": result.searches, "shortlist": result.shortlist,
        }
        if self.trace is not None:
            record = {**self.last_diagnostics, "layouts": [layout.tolist() for layout in result.layouts]}
            with self.trace.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        if self.verbose:
            print(f"Uncapped topology {block_count} blocks, A calls {len(result.layouts)}, "
                  f"finalists {len(result.shortlist) - 1}, "
                  f"1024-beam fast scores {result.searches['1024']['fast_scores']}", flush=True)
        return [tuple(row) for row in result.layouts[result.methods[PRIMARY]["endpoint"]].tolist()]
