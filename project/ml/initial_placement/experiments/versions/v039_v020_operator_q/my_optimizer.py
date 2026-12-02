"""Official v020 Transformer placement followed by the frozen v048 refiner."""

from pathlib import Path
import time

import torch

from project.ml.initial_placement.experiments.versions.v020_refined_reference.my_optimizer import (
    CHECKPOINT as STAGE_ONE_CHECKPOINT, MyOptimizer as StageOne,
)
from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.search import InitialPlacement
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import REFERENCE_FEATURES
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.models import Regressor
from project.ml.layout_refinement.experiments.versions.v048_operator_q.moves import warmup
from project.ml.layout_refinement.experiments.versions.v048_operator_q.policy import OperatorPolicy
from project.ml.layout_refinement.experiments.versions.v048_operator_q.search import OperatorRefiner
from project.scripts.experiment_store import checkpoint_paths, sha256


class MyOptimizer(StageOne):
    def __init__(self, verbose=False):
        start = time.perf_counter()
        paths = checkpoint_paths(Path(__file__).resolve().parent)
        if paths["stage_one"] != STAGE_ONE_CHECKPOINT.resolve():
            raise ValueError("declared stage-one checkpoint differs from the v020 loader")
        super().__init__(verbose)
        self.stage_one_source = {
            "version": "v020_refined_reference",
            "checkpoint_sha256": sha256(paths["stage_one"]),
        }
        self.refiner = OperatorRefiner(
            Regressor.load(paths["reference"], REFERENCE_FEATURES, "reference"),
            OperatorPolicy.load(paths["operator_q"]),
        )
        warmup()
        self._synchronize()
        self.initialization_seconds = time.perf_counter() - start

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        self._synchronize()
        start = time.perf_counter()
        inputs = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                  pins_pos, constraints, target_positions)
        initial = InitialPlacement(super().solve(*inputs), self.stage_one_source)
        self._synchronize()
        handed_off = time.perf_counter()
        stage_one = self.last_diagnostics if block_count else {}
        result = self.refiner.refine(ProblemInput.from_solve(*inputs), initial)
        layout = [tuple(row) for row in result.layout.tolist()]
        self.last_diagnostics = {
            "stage_one": stage_one,
            "stage_one_source": self.stage_one_source,
            "stage_one_seconds": handed_off - start,
            "stage_two_seconds": time.perf_counter() - handed_off,
            "refinement": dict(result.diagnostics, schema_version=result.schema_version),
            "initialization_seconds": self.initialization_seconds,
        }
        return layout
