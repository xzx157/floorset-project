"""GroupFlow plus planned-budget topology selection with measured work counts."""
from dataclasses import asdict
from pathlib import Path
import time
from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.search import InitialPlacement
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import GuidedTopologyRefiner,GuidedSearchConfig
from project.ml.layout_refinement.experiments.versions.v016_work_control.engine import solve
from project.ml.layout_refinement.experiments.versions.v016_work_control.model import load_model
from project.scripts.experiment_store import checkpoint_paths,sha256
from project.traditional.experiments.versions.v002_groupflow import my_optimizer as groupflow


class MyOptimizer(groupflow.MyOptimizer):
    def __init__(self,verbose=False):
        start=time.perf_counter()
        super().__init__(verbose)
        paths=checkpoint_paths(Path(__file__).resolve().parent)
        self.refiner=GuidedTopologyRefiner.from_checkpoints(paths['refinement'],paths['references'],config=GuidedSearchConfig(use_prediction=False))
        self.model=load_model(paths['post_sizing'])
        expected=dict(actor_sha256=sha256(paths['refinement']),reference_model_sha256=sha256(paths['references']),
            search_config=asdict(self.refiner.geometry_config),annealing=asdict(self.refiner.annealing),initial_cap=4,pool=512,per_lp_seconds=1.)
        if any(self.model.metadata.get(k)!=v for k,v in expected.items()):
            raise ValueError('budget forecast provenance/configuration mismatch')
        self.initialization_seconds=time.perf_counter()-start

    def solve(self,block_count,area_targets,b2b_connectivity,p2b_connectivity,pins_pos,constraints,target_positions=None):
        inputs=(block_count,area_targets,b2b_connectivity,p2b_connectivity,pins_pos,constraints,target_positions)
        initial=InitialPlacement(super().solve(*inputs),{'version':'v002_groupflow'})
        problem=ProblemInput.from_solve(*inputs)
        layout,self.last_refinement=solve(problem,initial,self.refiner.policy,self.refiner.reference_model,
            self.refiner.geometry_config,self.refiner.annealing,fixed=False,final_cap=16,model=self.model)
        if self.verbose:
            r=self.last_refinement
            print(f"Budgeted search: sizing={len(r['passes'])} lp={r['lp_calls']} censored={r['prefix_censored']} seconds={r['seconds']:.6f}")
        return [tuple(row) for row in layout.tolist()]
