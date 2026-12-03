"""Uniform seed scheduling changes, not case-specific memorization."""
import json
from types import FunctionType,MethodType
import torch
from project.ml.initial_placement.experiments.versions.v069_unfrozen_transformer import my_optimizer as parent
from project.ml.initial_placement.experiments.versions.v052_compiled_geometry.runtime import fork

class SeedOptimizer(parent.MyOptimizer):
    def __init__(self,folder,verbose=False):
        super().__init__(verbose)
        config=json.loads((folder/'CONFIG.json').read_text())
        original=self.legalizer.solve.__wrapped__
        old=original.__globals__['legalize'].__globals__
        legalize=fork('v074_first41.legalize',repair=old['repair'],optimize=old['optimize'],
            group_tree=old['group_tree'],valid_layout=old['valid_layout'],LayoutQuality=old['LayoutQuality'],
            PRIMARY_SEED=config['primary_seed'],SECONDARY_SEEDS=tuple(config['secondary_seeds']),
            START_FACTOR=config['start_factor']).legalize
        function=FunctionType(original.__code__,dict(original.__globals__,legalize=legalize),original.__name__,original.__defaults__,original.__closure__)
        self.legalizer.solve=MethodType(torch.inference_mode()(function),self.legalizer)
