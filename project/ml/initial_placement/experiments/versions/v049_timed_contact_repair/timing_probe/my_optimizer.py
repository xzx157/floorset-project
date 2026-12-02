"""Paired timing probe for two unchanged, frozen geometry implementations."""

import json
import os
from pathlib import Path
import time

from iccad2026_evaluate import FloorplanOptimizer
from project.ml.initial_placement.experiments.versions.v048_exact_geometry.geometry import refine as baseline
from project.ml.initial_placement.experiments.versions.v048_exact_geometry.sweep import warmup as warmup_sweep
from project.ml.initial_placement.experiments.versions.v049_timed_contact_repair.geometry import refine
from project.ml.initial_placement.experiments.versions.v049_timed_contact_repair.repair import warmup
from project.ml.layout_refinement.experiments.versions.v052_legalize_topology_geometry_ab.pipeline import (
    TransformerLegalizer,
)
from project.ml.layout_refinement.geometry import ProblemInput
from project.scripts.experiment_store import checkpoint_paths


class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        checkpoint = checkpoint_paths(Path(__file__).resolve().parent)["stage_one"]
        self.legalizer = TransformerLegalizer(checkpoint)
        warmup_sweep()
        warmup()
        self.trace = Path(os.environ["FLOORSET_TIMING_TRACE"])

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        if not block_count:
            return []
        started = time.perf_counter()
        args = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                pins_pos, constraints, target_positions)
        initial = self.legalizer.solve(*args)
        problem = ProblemInput.from_solve(*args)
        common = time.perf_counter() - started
        neural = initial.diagnostics["neural_rectangles"]
        record = {"blocks": block_count, "common_seconds": common}
        names = ("v048", "v049")
        for version in names[::1 if block_count % 2 == 0 else -1]:
            began = time.perf_counter()
            if version == "v048":
                layout, diagnostics = baseline(problem, initial.layout, neural)
            else:
                layout, diagnostics = refine(problem, initial.layout, neural, common)
            positions = [tuple(row) for row in layout.tolist()]
            elapsed = time.perf_counter() - began
            record[version] = {"geometry_seconds": elapsed, "positions": positions, "work": diagnostics}
        if self.verbose:
            with self.trace.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, allow_nan=False) + "\n")
        return record["v049"]["positions"]
