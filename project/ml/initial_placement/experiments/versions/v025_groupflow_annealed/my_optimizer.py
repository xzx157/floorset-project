"""Official GroupFlow and PPO entry point with annealed sizes."""

from pathlib import Path
import time

from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.search import InitialPlacement, SearchBudget
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.search import (
    AnnealedTopologyRefiner,
)
from project.scripts.experiment_store import checkpoint_paths
from project.traditional.experiments.versions.v002_groupflow import my_optimizer as groupflow


class MyOptimizer(groupflow.MyOptimizer):
    def __init__(self, verbose=False):
        started = time.perf_counter()
        super().__init__(verbose)
        path = checkpoint_paths(Path(__file__).resolve().parent)["refinement"]
        self.refiner = AnnealedTopologyRefiner.from_checkpoint(path)
        self.budget = SearchBudget()
        self.initialization_seconds = time.perf_counter() - started
        if self.verbose:
            print(f"PPO init: {self.initialization_seconds:.6f}s")

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        started = time.perf_counter()
        args = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                pins_pos, constraints, target_positions)
        initial = InitialPlacement(super().solve(*args), {"version": "v002_groupflow"})
        handed_off = time.perf_counter()
        problem = ProblemInput.from_solve(*args)
        result = self.refiner.refine(problem, initial, self.budget)
        positions = [tuple(row) for row in result.layout.tolist()]
        if self.verbose:
            stats = result.diagnostics["annealing"]
            print(f"PPO annealed: blocks={block_count} steps={result.steps} episodes={result.episodes} "
                  f"size_trials={result.size_trials} lp_calls={result.lp_calls} "
                  f"visited_units={stats['visited_units']}/{stats['units']} "
                  f"uphill={stats['uphill_moves']} stop={result.stop_reason} "
                  f"proxy={result.initial_cost:.9g}->{result.best_cost:.9g} "
                  f"stage_one_seconds={handed_off - started:.6f} "
                  f"stage_two_seconds={time.perf_counter() - handed_off:.6f}")
        return positions
