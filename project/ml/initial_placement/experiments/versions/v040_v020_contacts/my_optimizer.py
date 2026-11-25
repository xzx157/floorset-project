"""Run v020 and the existing operator search, then repair remaining contacts."""

from pathlib import Path
import time

from project.ml.initial_placement.experiments.versions.v039_v020_operator_q.my_optimizer import (
    MyOptimizer as OperatorPipeline,
)
from project.ml.layout_refinement.experiments.versions.v050_residual_contacts.search import ContactRefiner
from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.search import InitialPlacement
from project.scripts.experiment_store import checkpoint_paths


class MyOptimizer(OperatorPipeline):
    def __init__(self, verbose=False):
        start = time.perf_counter()
        folder = Path(__file__).resolve().parent
        parent = folder.with_name("v039_v020_operator_q")
        if checkpoint_paths(folder) != checkpoint_paths(parent):
            raise ValueError("contact pipeline must declare the checkpoints loaded by v039")
        super().__init__(verbose)
        self.contacts = ContactRefiner(self.refiner.reference_model)
        self.initialization_seconds = time.perf_counter() - start

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        inputs = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                  pins_pos, constraints, target_positions)
        first = super().solve(*inputs)
        if not block_count:
            return first
        start = time.perf_counter()
        result = self.contacts.refine(ProblemInput.from_solve(*inputs),
                                      InitialPlacement(first, self.stage_one_source))
        layout = [tuple(row) for row in result.layout.tolist()]
        elapsed = time.perf_counter() - start
        self.last_diagnostics["stage_two_operator_seconds"] = self.last_diagnostics["stage_two_seconds"]
        self.last_diagnostics["stage_two_seconds"] += elapsed
        self.last_diagnostics["stage_two_contact_seconds"] = elapsed
        self.last_diagnostics["contact_refinement"] = dict(result.diagnostics,
                                                           schema_version=result.schema_version)
        return layout
