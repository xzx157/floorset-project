"""Frozen v050 operations with equivalent compiled geometry kernels."""
import time
from types import FunctionType,MethodType
import torch
from ..v050_ecbl_slot_search.my_optimizer import MyOptimizer as OriginalOptimizer
from .kernels import warmup
from .runtime import build

class MyOptimizer(OriginalOptimizer):
    def __init__(self,verbose=False):
        started=time.perf_counter()
        super().__init__(verbose)
        warmup()
        legalize,geometry=build()
        original=self.legalizer.solve.__wrapped__
        function=FunctionType(original.__code__,dict(original.__globals__,legalize=legalize),
                              original.__name__,original.__defaults__,original.__closure__)
        self.legalizer.solve=MethodType(torch.inference_mode()(function),self.legalizer)
        original=OriginalOptimizer.solve
        function=FunctionType(original.__code__,dict(original.__globals__,refine_geometry=geometry),
                              original.__name__,original.__defaults__)
        self._solve=MethodType(function,self)
        self._synchronize()
        self.initialization_seconds=time.perf_counter()-started

    def solve(self,block_count,area_targets,b2b_connectivity,p2b_connectivity,
              pins_pos,constraints,target_positions=None):
        return self._solve(block_count,area_targets,b2b_connectivity,p2b_connectivity,
                           pins_pos,constraints,target_positions)
