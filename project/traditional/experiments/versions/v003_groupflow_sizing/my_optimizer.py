"""GroupFlow followed by broad, low-temperature sizing at its fixed topology."""

import time

import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.search import SearchConfig
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import Incompatible
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.environment import (
    TopologyEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig, evaluate_sizes,
)
from project.traditional.experiments.versions.v002_groupflow import my_optimizer as groupflow


class MyOptimizer(groupflow.MyOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        self.config = SearchConfig()
        self.sizing = AnnealingConfig(initial_temperature=1e-9, final_temperature=1e-9)

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        args = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                pins_pos, constraints, target_positions)
        initial = super().solve(*args)
        if block_count == 0:
            return initial
        problem = ProblemInput.from_solve(*args)
        layout = np.asarray(initial)
        try:
            env = TopologyEnvironment(problem, layout, self.config.extend_factor)
        except Incompatible:
            return initial
        initial_cost = env.objective.measure(layout)[0]
        result = evaluate_sizes(env, env.initial, self.config, self.sizing, self.sizing.lp_trials,
                                time.perf_counter() + 2., 1., 0)
        if self.verbose:
            print(f"Fixed sizing: blocks={block_count} size_trials={result.trials} lp_calls={result.lp_calls} "
                  f"visited_units={result.visited_units}/{result.units} "
                  f"proxy={initial_cost:.9g}->{min(initial_cost, result.cost):.9g}")
        if result.layout is not None and result.cost < initial_cost:
            return [tuple(row) for row in result.layout.tolist()]
        return initial
