"""Keep recovery for explicit soft violations, independently of wire/area proxies."""
import json
from types import FunctionType,MethodType
import torch
from project.ml.initial_placement.experiments.versions.v100_gap_relaxed import runtime as parent
from project.ml.initial_placement.experiments.versions.v052_compiled_geometry.runtime import fork
class SoftAwareOptimizer(parent.ProjectionOptimizer):
    def __init__(self,folder,verbose=False):
        super().__init__(folder,verbose)
        cfg=json.loads((folder/'CONFIG.json').read_text());original=self.legalizer.solve.__wrapped__
        old=original.__globals__['legalize'].__globals__
        geometry=self._configured_solve.__func__.__globals__['refine_geometry'].__globals__
        legalize=fork('v106_soft_guard.legalize',repair=old['repair'],optimize=old['optimize'],group_tree=old['group_tree'],valid_layout=old['valid_layout'],LayoutQuality=old['LayoutQuality'],START_FACTOR=cfg['restart_quality_cap'],CONTACT_ROUNDS=cfg['contact_rounds'],PRIMARY_SEED=cfg['primary_seed'],SECONDARY_SEEDS=tuple(cfg['secondary_seeds']),SOFT_METRICS=geometry['primitives']).legalize
        function=FunctionType(original.__code__,dict(original.__globals__,legalize=legalize),original.__name__,original.__defaults__,original.__closure__)
        self.legalizer.solve=MethodType(torch.inference_mode()(function),self.legalizer)
