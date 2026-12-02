"""Post-legalization topology Q followed by the v020 geometry backend."""

from pathlib import Path
import time

import torch

from iccad2026_evaluate import FloorplanOptimizer
from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import load_reference_model
from project.ml.layout_refinement.experiments.versions.v052_legalize_topology_geometry_ab.pipeline import (
    TransformerLegalizer,
)
from project.ml.layout_refinement.experiments.versions.v055_topology_a_q.policy import DispatchPolicy
from project.ml.layout_refinement.experiments.versions.v055_topology_a_q.search import refine
from project.scripts.experiment_store import checkpoint_paths


class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        started = time.perf_counter()
        paths = checkpoint_paths(Path(__file__).resolve().parent)
        self.legalizer = TransformerLegalizer(paths["stage_one"])
        self.reference = load_reference_model(paths["reference"])
        self.policy = DispatchPolicy.load(paths["topology_q"])
        self._synchronize()
        self.initialization_seconds = time.perf_counter() - started
        self.last_diagnostics = None

    def _synchronize(self):
        if self.legalizer.device.type == "cuda":
            torch.cuda.synchronize(self.legalizer.device)

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        if not block_count:
            self.last_diagnostics = {"a_calls": 0, "fast_scores": 0}
            return []
        inputs = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                  pins_pos, constraints, target_positions)
        self._synchronize()
        started = time.perf_counter()
        initial = self.legalizer.solve(*inputs)
        self._synchronize()
        handoff = time.perf_counter()
        result = refine(ProblemInput.from_solve(*inputs), initial.layout,
                        initial.diagnostics["neural_rectangles"], self.reference, self.policy)
        self.last_diagnostics = {
            **result.diagnostics, "layout_source": initial.schema_version,
            "checkpoint_sha256": self.legalizer.checkpoint_sha256,
            "legalize_seconds": handoff - started, "initialization_seconds": self.initialization_seconds,
        }
        if self.verbose:
            print(f"Topology Q: {self.last_diagnostics}")
        return [tuple(row) for row in result.layout.tolist()]
