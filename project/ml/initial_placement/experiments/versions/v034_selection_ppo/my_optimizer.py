"""Official interface for calibrated geometry and a new shortlist-selection PPO."""
from pathlib import Path
import time
from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.search import InitialPlacement
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import SearchConfig
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import AnnealingConfig
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import REFERENCE_FEATURES
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.models import Regressor
from project.ml.layout_refinement.experiments.versions.v017_selection_ppo.policy import Policy
from project.ml.layout_refinement.experiments.versions.v017_selection_ppo.search import solve
from project.scripts.experiment_store import checkpoint_paths,sha256
from project.traditional.experiments.versions.v002_groupflow import my_optimizer as groupflow


class MyOptimizer(groupflow.MyOptimizer):
    def __init__(self,verbose=False):
        started=time.perf_counter();super().__init__(verbose)
        paths=checkpoint_paths(Path(__file__).resolve().parent)
        self.policy=Policy.load(paths['refinement'])
        self.reference=Regressor.load(paths['references'],REFERENCE_FEATURES,'reference')
        m=self.policy.metadata
        expected=dict(reference_sha256=sha256(paths['references']),fast_limit=4096,pool_limit=24,raw_window=128,raw_keep=8,initial_cap=16,budget_grid=[8,16])
        if any(m.get(k)!=v for k,v in expected.items()):raise ValueError('PPO geometry/observation contract mismatch')
        self.geometry=SearchConfig(**m['geometry']);self.annealing=AnnealingConfig(**m['annealing'])
        self.initialization_seconds=time.perf_counter()-started

    def solve(self,block_count,area_targets,b2b_connectivity,p2b_connectivity,pins_pos,constraints,target_positions=None):
        args=(block_count,area_targets,b2b_connectivity,p2b_connectivity,pins_pos,constraints,target_positions)
        initial=InitialPlacement(super().solve(*args),dict(version='v002_groupflow'))
        problem=ProblemInput.from_solve(*args)
        layout,self.last_refinement=solve(problem,initial,self.reference,self.geometry,self.annealing,self.policy,fixed=False)
        if self.verbose:
            r=self.last_refinement;print(f"Selection PPO: lp={r['lp_calls']} raw_scores={r['fast_scores']} seconds={r['seconds']:.6f}")
        return [tuple(r) for r in layout.tolist()]
