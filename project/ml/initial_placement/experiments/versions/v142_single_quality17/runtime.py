"""Separate original complete hard recovery from one quality-only extra seed."""
import json
from types import FunctionType,MethodType
import torch
from ..v125_skip_zero_work.runtime import SpeedOptimizer
from . import legalize as schedule

class SingleQualityOptimizer(SpeedOptimizer):
    def __init__(self,folder,verbose=False):
        super().__init__(folder,verbose)
        cfg=json.loads((folder/'CONFIG.json').read_text())
        original=self.legalizer.solve.__wrapped__;old=original.__globals__['legalize']
        legalize=FunctionType(schedule.legalize.__code__,dict(old.__globals__,QUALITY_SECONDARY=tuple(cfg['quality_secondary'])),schedule.legalize.__name__,schedule.legalize.__defaults__)
        function=FunctionType(original.__code__,dict(original.__globals__,legalize=legalize),original.__name__,original.__defaults__,original.__closure__)
        self.legalizer.solve=MethodType(torch.inference_mode()(function),self.legalizer)
