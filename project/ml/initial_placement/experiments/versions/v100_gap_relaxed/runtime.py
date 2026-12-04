"""Control optimality tolerance separately from actual hard-feasibility checks."""
import json
from types import FunctionType
from project.ml.initial_placement.experiments.versions.v097_clarabel011_qdldl import runtime as parent

class ProjectionOptimizer(parent.BackendOptimizer):
    def __init__(self,folder,verbose=False):
        super().__init__(folder,verbose)
        cfg=json.loads((folder/'CONFIG.json').read_text())
        initial=self.legalizer.solve.__wrapped__.__globals__['legalize'].__globals__
        original=initial['repair'];backend=original.__globals__['clarabel']
        class Settings:
            def __getattr__(self,name):return getattr(backend,name)
            def DefaultSolver(self,*args):
                settings=args[-1]
                settings.tol_gap_abs=settings.tol_gap_rel=cfg['projection_gap']
                settings.tol_feas=cfg['projection_feas']
                settings.iterative_refinement_max_iter=cfg['refinement_iterations']
                return backend.DefaultSolver(*args)
        scope=dict(original.__globals__,clarabel=Settings());defaults=list(original.__defaults__);defaults[-2]=cfg['projection_rounds']
        function=FunctionType(original.__code__,scope,original.__name__,tuple(defaults),original.__closure__)
        scope['repair']=function;initial['repair']=function
