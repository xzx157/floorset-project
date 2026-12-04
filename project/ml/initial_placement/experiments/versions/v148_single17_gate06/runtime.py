"""Combine independently described policies without patching archived modules."""
import json
from types import FunctionType,MethodType
from ..v142_single_quality17.runtime import SingleQualityOptimizer
from ..v144_exact_gate03 import geometry

class CombinedOptimizer(SingleQualityOptimizer):
    def __init__(self,folder,verbose=False):
        super().__init__(folder,verbose)
        cfg=json.loads((folder/'CONFIG.json').read_text())
        old=self._configured_solve.__func__;scope=old.__globals__['refine_geometry'].__globals__
        refine=FunctionType(geometry.refine.__code__,dict(scope,EXACT_GATE=cfg['exact_gate']),geometry.refine.__name__,geometry.refine.__defaults__)
        solve=FunctionType(old.__code__,dict(old.__globals__,refine_geometry=refine),old.__name__,old.__defaults__)
        self._configured_solve=MethodType(solve,self)
