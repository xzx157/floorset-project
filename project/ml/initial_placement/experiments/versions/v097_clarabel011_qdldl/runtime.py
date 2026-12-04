"""Replace only owned private function/class globals; archived modules unchanged."""
import json
from types import FunctionType
from project.ml.initial_placement.experiments.versions.v086_half_geometry import runtime as parent
from .backend import load

def clone_class(original,backend):
    attrs={}
    for name,value in vars(original).items():
        if name in ('__dict__','__weakref__'):continue
        if isinstance(value,FunctionType):
            method=value
            value=FunctionType(method.__code__,dict(method.__globals__,clarabel=backend),method.__name__,method.__defaults__,method.__closure__)
            value.__kwdefaults__=method.__kwdefaults__
        attrs[name]=value
    return type(original.__name__,original.__bases__,attrs)

class BackendOptimizer(parent.GeometryOptimizer):
    def __init__(self,folder,verbose=False):
        super().__init__(folder,verbose)
        cfg=json.loads((folder/'CONFIG.json').read_text());backend=load(cfg['linear_backend'],cfg['linear_threads'])
        initial=self.legalizer.solve.__wrapped__.__globals__['legalize'].__globals__
        initial['repair'].__globals__['clarabel']=backend
        geometry=self._configured_solve.__func__.__globals__['refine_geometry'].__globals__
        for key in ['polish','refine_exact','refine_shapes']:
            scope=geometry[key].__globals__;scope['clarabel']=backend
            if 'ConicRows' in scope:scope['ConicRows']=clone_class(scope['ConicRows'],backend)
