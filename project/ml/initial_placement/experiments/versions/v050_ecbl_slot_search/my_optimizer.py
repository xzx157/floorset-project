"""Run v049 geometry followed by bounded ECBL room exchanges."""

from pathlib import Path
import time

import torch
from iccad2026_evaluate import FloorplanOptimizer

from project.ml.layout_refinement.geometry import ProblemInput
from project.scripts.experiment_store import checkpoint_paths

from project.ml.initial_placement.experiments.versions.v049_timed_contact_repair.geometry import (
    refine as refine_geometry,
)
from project.ml.initial_placement.experiments.versions.v050_ecbl_slot_search.search import refine
from project.ml.layout_refinement.experiments.versions.v052_legalize_topology_geometry_ab.pipeline import (
    TransformerLegalizer,
)
from project.ml.initial_placement.experiments.versions.v048_exact_geometry.sweep import warmup as warmup_sweep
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

    def _refine_topology(self, problem, layout, prior_seconds, hint):
        return refine(problem, layout, prior_seconds, soft_hint=hint)

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        if not block_count:
            self.last_diagnostics = None
            return []
        args = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                pins_pos, constraints, target_positions)
        self._synchronize()
        started = time.perf_counter()
        initial = self.legalizer.solve(*args)
        self._synchronize()
        legalize_seconds = time.perf_counter() - started
        problem = ProblemInput.from_solve(*args)
        layout, geometry = refine_geometry(problem, initial.layout, initial.diagnostics["neural_rectangles"],
                                           time.perf_counter() - started)
        hint = None if geometry["fallback"] else geometry["repair"]["soft_after"]
        layout, ecbl = self._refine_topology(problem, layout, time.perf_counter() - started, hint)
        self.last_diagnostics = {**geometry, "ecbl": ecbl, "legalize_seconds": legalize_seconds,
                                 "initialization_seconds": self.initialization_seconds}
        if self.verbose:
            print(f"ECBL exchanges: {ecbl}")
        return [tuple(row) for row in layout.tolist()]
