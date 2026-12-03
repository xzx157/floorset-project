"""Bind an immutable legality policy without modifying archived modules."""
from types import FunctionType,MethodType
import torch
from project.ml.initial_placement.experiments.versions.v052_compiled_geometry.runtime import fork

def configure(legalizer,config):
    original=legalizer.solve.__wrapped__
    old=original.__globals__['legalize'].__globals__
    legalize=fork('v080_confidence300.legalize',repair=old['repair'],optimize=old['optimize'],group_tree=old['group_tree'],valid_layout=old['valid_layout'],LayoutQuality=old['LayoutQuality'],PRIMARY_SEED=config['primary_seed'],SECONDARY_SEEDS=tuple(config['secondary_seeds']),START_FACTOR=config['start_factor'],CONTACT_ROUNDS=config['contact_rounds'],DISABLE_QUALITY_RESTARTS=config['disable_quality_restarts']).legalize
    f=FunctionType(original.__code__,dict(original.__globals__,legalize=legalize),original.__name__,original.__defaults__,original.__closure__)
    legalizer.solve=MethodType(torch.inference_mode()(f),legalizer)
