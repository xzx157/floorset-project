"""Evaluate the direct Transformer and uncapped geometry route."""

from pathlib import Path
import time

from iccad2026_evaluate import FloorplanOptimizer
from project.ml.initial_placement.experiments.versions.v046_uncapped_geometry.geometry import full_a
from project.ml.layout_refinement.experiments.versions.v052_legalize_topology_geometry_ab.pipeline import (
    TransformerLegalizer,
)
from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.scripts.experiment_store import checkpoint_paths


class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        started = time.perf_counter()
        checkpoint = checkpoint_paths(Path(__file__).resolve().parent)["stage_one"]
        self.legalizer = TransformerLegalizer(checkpoint)
        self.initialization_seconds = time.perf_counter() - started
        self.last_diagnostics = None

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        if not block_count:
            self.last_diagnostics = {"a_calls": 0}
            return []
        inputs = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                  pins_pos, constraints, target_positions)
        initial = self.legalizer.solve(*inputs)
        problem = ProblemInput.from_solve(*inputs)
        layout, work = full_a(problem, initial.layout, initial.diagnostics["neural_rectangles"])
        fallback = not check_layout(problem, layout).is_feasible
        if fallback:
            layout = initial.layout
        self.last_diagnostics = {
            **work, "a_calls": 1, "fallback": fallback, "layout_source": initial.schema_version,
            "legalize_seconds": initial.diagnostics["seconds"],
            "initialization_seconds": self.initialization_seconds,
        }
        if self.verbose:
            print(f"Uncapped geometry A: {self.last_diagnostics}")
        return [tuple(row) for row in layout.tolist()]
