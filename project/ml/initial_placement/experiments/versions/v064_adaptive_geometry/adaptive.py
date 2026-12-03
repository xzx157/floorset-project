"""Preserve work on residual constraints, avoid repeated LPs on clean starts."""
import json
from types import FunctionType,MethodType
from project.ml.initial_placement.experiments.versions.v059_compiled_pipeline.runtime import ConfiguredOptimizer
from project.ml.initial_placement.experiments.versions.v054_eager_kernels.runtime import build
from project.ml.initial_placement.experiments.versions.v020_refined_reference.kernels import LayoutQuality
from project.ml.initial_placement.experiments.versions.v020_refined_reference.polish import primitives
from project.ml.initial_placement.experiments.versions.v050_ecbl_slot_search.my_optimizer import MyOptimizer as Original

class AdaptiveOptimizer(ConfiguredOptimizer):
    def __init__(self,folder,verbose=False):
        super().__init__(folder,verbose)
        threshold=json.loads((folder/'CONFIG.json').read_text())['full_if_soft_exceeds']
        fast=self._configured_solve.__func__.__globals__['refine_geometry']
        _,full=build()
        def adaptive(problem,layout,neural,prior):
            q=LayoutQuality(problem.area_targets,problem.constraints,problem.b2b_connectivity,problem.p2b_connectivity,problem.pins_pos)
            soft=primitives(layout,q)[2]
            function=full if soft>threshold else fast
            output,diagnostics=function(problem,layout,neural,prior)
            diagnostics['work_mode']='full' if function is full else 'fast'
            diagnostics['initial_soft']=soft
            return output,diagnostics
        original=Original.solve
        fn=FunctionType(original.__code__,dict(original.__globals__,refine_geometry=adaptive),original.__name__,original.__defaults__)
        self._configured_solve=MethodType(fn,self)
