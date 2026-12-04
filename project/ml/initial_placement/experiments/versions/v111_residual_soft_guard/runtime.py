"""Residual constraint scheduling and full initialization/search accounting."""
import json,time
from types import FunctionType,MethodType
import torch
from project.ml.initial_placement.experiments.versions.v106_soft_guard import runtime as parent
from project.ml.initial_placement.experiments.versions.v052_compiled_geometry.runtime import fork
class ResidualOptimizer(parent.SoftAwareOptimizer):
    def __init__(self,folder,verbose=False):
        started=time.perf_counter();super().__init__(folder,verbose)
        cfg=json.loads((folder/'CONFIG.json').read_text());original=self.legalizer.solve.__wrapped__;old=original.__globals__['legalize'].__globals__
        legalize=fork('v111_residual_soft_guard.legalize',repair=old['repair'],optimize=old['optimize'],group_tree=old['group_tree'],valid_layout=old['valid_layout'],LayoutQuality=old['LayoutQuality'],START_FACTOR=cfg['restart_quality_cap'],CONTACT_ROUNDS=cfg['contact_rounds'],PRIMARY_SEED=cfg['primary_seed'],SECONDARY_SEEDS=tuple(cfg['secondary_seeds']),SOFT_METRICS=old['SOFT_METRICS'],MAX_RESIDUAL_RATE=cfg['max_residual_rate']).legalize
        self._initial_search=None
        def recorded(*args,**kwargs):
            layout,diagnostic=legalize(*args,**kwargs);self._initial_search=dict(diagnostic)
            return layout,diagnostic
        function=FunctionType(original.__code__,dict(original.__globals__,legalize=recorded),original.__name__,original.__defaults__,original.__closure__)
        self.legalizer.solve=MethodType(torch.inference_mode()(function),self.legalizer)
        self._synchronize();self.initialization_seconds=time.perf_counter()-started
    def solve(self,block_count,area_targets,b2b_connectivity,p2b_connectivity,pins_pos,constraints,target_positions=None):
        result=super().solve(block_count,area_targets,b2b_connectivity,p2b_connectivity,pins_pos,constraints,target_positions)
        if self.last_diagnostics is not None:self.last_diagnostics['initial_search']=self._initial_search
        return result
