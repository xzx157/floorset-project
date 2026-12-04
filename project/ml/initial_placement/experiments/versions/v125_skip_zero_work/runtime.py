"""Private acceleration graph, with precision flags restored after forward."""
import json
from types import FunctionType, MethodType
import torch
from project.ml.initial_placement.experiments.versions.v100_gap_relaxed.runtime import ProjectionOptimizer
from project.ml.initial_placement.experiments.versions.v052_compiled_geometry.runtime import fork
from . import geometry

class PrecisionForward(torch.nn.Module):
    def __init__(self,model,precision):
        super().__init__(); self.model=model; self.precision=precision
    def forward(self,batch):
        if self.precision == 'tf32':
            old=torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32=True
                return self.model(batch)
            finally:
                torch.backends.cuda.matmul.allow_tf32=old
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.model(batch)

class SpeedOptimizer(ProjectionOptimizer):
    def __init__(self,folder,verbose=False):
        super().__init__(folder,verbose)
        cfg=json.loads((folder/'CONFIG.json').read_text())
        old=self._configured_solve.__func__
        scope=old.__globals__['refine_geometry'].__globals__
        refine=FunctionType(geometry.refine.__code__,scope,geometry.refine.__name__,geometry.refine.__defaults__)
        solve=FunctionType(old.__code__,dict(old.__globals__,refine_geometry=refine),old.__name__,old.__defaults__)
        self._configured_solve=MethodType(solve,self)
        if cfg.get('direct_lbfgsb'):
            from ..v126_direct_lbfgsb.driver import minimize
            continuous=fork('v059_compiled_pipeline.continuous',ITERATIONS=tuple(cfg['continuous_iterations']),minimize=minimize)
            self.legalizer.solve.__wrapped__.__globals__['legalize'].__globals__['optimize']=continuous.optimize
        if cfg.get('neural_precision'):
            assert self.legalizer.device.type=='cuda'
            self.legalizer.model=PrecisionForward(self.legalizer.model,cfg['neural_precision']).eval()
