"""Official seven-input v020 + ECBL PPO entry point."""

from pathlib import Path
import time

from project.ml.initial_placement.experiments.versions.v020_refined_reference.my_optimizer import (
    CHECKPOINT as STAGE_ONE_CHECKPOINT, MyOptimizer as StageOne,
)
from project.ml.layout_refinement.experiments.versions.v001_lp_geometry.contracts import ProblemInput
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import (
    InitialPlacement, SearchBudget, TopologyRefiner,
)
from project.scripts.experiment_store import checkpoint_paths, sha256


class MyOptimizer(StageOne):
    def __init__(self, verbose=False):
        started = time.perf_counter()
        super().__init__(verbose)
        paths = checkpoint_paths(Path(__file__).resolve().parent)
        if paths["stage_one"] != STAGE_ONE_CHECKPOINT.resolve():
            raise ValueError("declared stage-one checkpoint differs from the v020 loader")
        path = paths["refinement"]
        self.search = TopologyRefiner.from_checkpoint(path)
        self.rl_sha256 = sha256(path)
        self.producer = dict(version="v020_refined_reference", seed=None,
                             checkpoint_sha256=sha256(STAGE_ONE_CHECKPOINT))
        self.search_budget = SearchBudget()
        self._sync()
        self.initialization_seconds = time.perf_counter() - started

    def _sync(self):
        if self.device.type == "cuda":
            import torch
            torch.cuda.synchronize(self.device)

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        self._sync()
        started = time.perf_counter()
        args = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                pins_pos, constraints, target_positions)
        initial = InitialPlacement(super().solve(*args), self.producer)
        self._sync()
        handed_off = time.perf_counter()
        stage_one = self.last_diagnostics if block_count else {}
        problem = ProblemInput.from_solve(*args)
        result = self.search.refine(problem, initial, self.search_budget)
        positions = [tuple(row) for row in result.layout.tolist()]
        finished = time.perf_counter()
        self.last_diagnostics = dict(stage_one=stage_one, stage_one_source=self.producer,
                                     rl_checkpoint_sha256=self.rl_sha256,
                                     initialization_seconds=self.initialization_seconds,
                                     stage_one_seconds=handed_off-started,
                                     stage_two_seconds=finished-handed_off,
                                     solve_seconds=finished-started,
                                     refinement={k: v for k, v in vars(result).items() if k != "layout"})
        return positions
