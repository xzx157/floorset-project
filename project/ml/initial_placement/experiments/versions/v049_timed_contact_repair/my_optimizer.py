"""Run the frozen Transformer and use bounded geometry to reduce timed cost."""

from pathlib import Path
import time

import torch

from iccad2026_evaluate import FloorplanOptimizer
from project.ml.layout_refinement.experiments.versions.v052_legalize_topology_geometry_ab.pipeline import (
    TransformerLegalizer,
)
from project.ml.layout_refinement.geometry import ProblemInput
from project.scripts.experiment_store import checkpoint_paths

from project.ml.initial_placement.experiments.versions.v048_exact_geometry.sweep import warmup as warmup_sweep
from project.ml.initial_placement.experiments.versions.v049_timed_contact_repair.geometry import refine
from project.ml.initial_placement.experiments.versions.v049_timed_contact_repair.repair import warmup


class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        started = time.perf_counter()
        checkpoint = checkpoint_paths(Path(__file__).resolve().parent)["stage_one"]
        self.legalizer = TransformerLegalizer(checkpoint)
        warmup_sweep()
        warmup()
        self._synchronize()
        self.initialization_seconds = time.perf_counter() - started
        self.last_diagnostics = None

    def _synchronize(self):
        if self.legalizer.device.type == "cuda":
            torch.cuda.synchronize(self.legalizer.device)

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        if not block_count:
            self.last_diagnostics = {}
            return []
        args = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                pins_pos, constraints, target_positions)
        self._synchronize()
        started = time.perf_counter()
        initial = self.legalizer.solve(*args)
        self._synchronize()
        legalize_seconds = time.perf_counter() - started
        problem = ProblemInput.from_solve(*args)
        elapsed = time.perf_counter() - started
        layout, work = refine(problem, initial.layout, initial.diagnostics["neural_rectangles"], elapsed)
        self.last_diagnostics = {**work, "legalize_seconds": legalize_seconds,
                                 "initialization_seconds": self.initialization_seconds}
        if self.verbose:
            print(f"Timed geometry: {self.last_diagnostics}")
        return [tuple(row) for row in layout.tolist()]
