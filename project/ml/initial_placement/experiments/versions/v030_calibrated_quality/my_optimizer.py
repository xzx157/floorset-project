"""Official GroupFlow + input-calibrated contest quality."""

from pathlib import Path
import time

from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.search import InitialPlacement
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import (
    GuidedSearchBudget, GuidedSearchConfig, GuidedTopologyRefiner,
)
from project.scripts.experiment_store import checkpoint_paths
from project.traditional.experiments.versions.v002_groupflow import my_optimizer as groupflow


class MyOptimizer(groupflow.MyOptimizer):
    def __init__(self, verbose=False):
        started = time.perf_counter()
        super().__init__(verbose)
        paths = checkpoint_paths(Path(__file__).resolve().parent)
        self.refiner = GuidedTopologyRefiner.from_checkpoints(
            paths["refinement"], paths["references"], config=GuidedSearchConfig(use_prediction=False))
        self.budget = GuidedSearchBudget()
        self.initialization_seconds = time.perf_counter() - started

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        started = time.perf_counter()
        inputs = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                  pins_pos, constraints, target_positions)
        initial = InitialPlacement(super().solve(*inputs), {"version": "v002_groupflow"})
        problem = ProblemInput.from_solve(*inputs)
        result = self.refiner.refine(problem, initial, self.budget)
        positions = [tuple(row) for row in result.layout.tolist()]
        if self.verbose:
            print(f"Guided topology: blocks={block_count} trials={result.topology_trials} "
                  f"unique={result.unique_topologies} expansions={result.expansions} "
                  f"sizing={result.sizing_evaluations} lp={result.lp_calls} "
                  f"proxy={result.initial_cost:.8g}->{result.best_cost:.8g} "
                  f"stop={result.stop_reason} solve_seconds={time.perf_counter()-started:.6f}")
        return positions
