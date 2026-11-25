"""Official inference with initial-topology sizing before the PPO search."""

from pathlib import Path
import time

from project.ml.initial_placement.experiments.versions.v025_groupflow_annealed import (
    my_optimizer as previous,
)
from project.ml.layout_refinement.experiments.versions.v008_sizing_first.search import (
    SizingFirstRefiner,
)
from project.ml.layout_refinement.search import SearchBudget
from project.scripts.experiment_store import checkpoint_paths
from project.traditional.experiments.versions.v002_groupflow import my_optimizer as groupflow


class MyOptimizer(previous.MyOptimizer):
    def __init__(self, verbose=False):
        started = time.perf_counter()
        groupflow.MyOptimizer.__init__(self, verbose)
        checkpoint = checkpoint_paths(Path(__file__).resolve().parent)["refinement"]
        self.refiner = SizingFirstRefiner.from_adapted_checkpoint(checkpoint)
        self.budget = SearchBudget()
        self.initialization_seconds = time.perf_counter() - started
        if self.verbose:
            print(f"PPO init: {self.initialization_seconds:.6f}s")
