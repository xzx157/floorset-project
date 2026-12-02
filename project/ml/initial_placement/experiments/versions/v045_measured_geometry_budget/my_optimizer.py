"""Run the full v020 geometry route from the explicit legalizer handoff."""

from pathlib import Path
import time

import torch

from iccad2026_evaluate import FloorplanOptimizer
from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.experiments.versions.v052_legalize_topology_geometry_ab.pipeline import (
    TransformerLegalizer,
)
from project.ml.layout_refinement.experiments.versions.v058_measured_geometry_budget.search import full_a
from project.scripts.experiment_store import checkpoint_paths


class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        started = time.perf_counter()
        paths = checkpoint_paths(Path(__file__).resolve().parent)
        self.legalizer = TransformerLegalizer(paths["stage_one"])
        self._synchronize()
        self.initialization_seconds = time.perf_counter() - started
        self.last_diagnostics = None

    def _synchronize(self):
        if self.legalizer.device.type == "cuda":
            torch.cuda.synchronize(self.legalizer.device)

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        if not block_count:
            self.last_diagnostics = {"a_calls": 0}
            return []
        inputs = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                  pins_pos, constraints, target_positions)
        self._synchronize()
        started = time.perf_counter()
        initial = self.legalizer.solve(*inputs)
        self._synchronize()
        handoff = time.perf_counter()
        problem = ProblemInput.from_solve(*inputs)
        layout, work = full_a(problem, initial.layout, initial.diagnostics["neural_rectangles"])
        self.last_diagnostics = {
            **work, "layout_source": initial.schema_version, "legalize_seconds": handoff - started,
            "initialization_seconds": self.initialization_seconds,
        }
        if self.verbose:
            print(f"Measured geometry budget: {self.last_diagnostics}")
        return [tuple(row) for row in layout.tolist()]
