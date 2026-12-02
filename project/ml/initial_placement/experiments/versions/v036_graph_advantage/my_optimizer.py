"""Original v032 inference, using the v019 topology-search actor weights."""
from pathlib import Path
import time
from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.search import InitialPlacement
from project.ml.layout_refinement.experiments.versions.v015_deferred_quality.search import GuidedSearchBudget
from project.ml.layout_refinement.experiments.versions.v018_graph_ppo.inference import load_refiner
from project.scripts.experiment_store import checkpoint_paths
from project.traditional.experiments.versions.v002_groupflow import my_optimizer as groupflow


class MyOptimizer(groupflow.MyOptimizer):
    def __init__(self,verbose=False):
        started=time.perf_counter();super().__init__(verbose)
        p=checkpoint_paths(Path(__file__).resolve().parent)
        self.refiner=load_refiner(p['refinement'],p['references'],p['post_sizing'])
        if self.refiner.policy.metadata.get('training_version')!='v019_graph_advantage':raise ValueError('expected v019 graph actor')
        self.budget=GuidedSearchBudget();self.initialization_seconds=time.perf_counter()-started

    def solve(self,block_count,area_targets,b2b_connectivity,p2b_connectivity,pins_pos,constraints,target_positions=None):
        args=(block_count,area_targets,b2b_connectivity,p2b_connectivity,pins_pos,constraints,target_positions)
        initial=InitialPlacement(super().solve(*args),{'version':'v002_groupflow'})
        result=self.refiner.refine(ProblemInput.from_solve(*args),initial,self.budget);self.last_refinement=result
        if self.verbose:print(f"Graph PPO: actor_used={result.diagnostics['actor_used']} raw_scores={result.fast_scores} lp={result.lp_calls}")
        return [tuple(row) for row in result.layout.tolist()]
