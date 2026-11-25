"""Official GroupFlow + learned rectangle-neighborhood scheduling entry point."""

from pathlib import Path
import time

from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.search import InitialPlacement
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import REFERENCE_FEATURES
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.models import Regressor
from project.ml.layout_refinement.experiments.versions.v048_operator_q.moves import warmup
from project.ml.layout_refinement.experiments.versions.v048_operator_q.policy import OperatorPolicy
from project.ml.layout_refinement.experiments.versions.v048_operator_q.search import OperatorRefiner
from project.scripts.experiment_store import checkpoint_paths
from project.traditional.experiments.versions.v002_groupflow import my_optimizer as groupflow


class MyOptimizer(groupflow.MyOptimizer):
    def __init__(self, verbose=False):
        started = time.perf_counter()
        super().__init__(verbose)
        paths = checkpoint_paths(Path(__file__).resolve().parent)
        self.refiner = OperatorRefiner(
            Regressor.load(paths["reference"], REFERENCE_FEATURES, "reference"),
            OperatorPolicy.load(paths["operator_q"]),
        )
        warmup()
        self.initialization_seconds = time.perf_counter() - started
        self.last_diagnostics = {}

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        args = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                pins_pos, constraints, target_positions)
        initial = InitialPlacement(super().solve(*args), {"version": "v002_groupflow"})
        result = self.refiner.refine(ProblemInput.from_solve(*args), initial)
        self.last_diagnostics = dict(result.diagnostics, schema_version=result.schema_version)
        if self.verbose:
            print(f"Operator Q blocks={block_count} {self.last_diagnostics}")
        return [tuple(row) for row in result.layout.tolist()]
