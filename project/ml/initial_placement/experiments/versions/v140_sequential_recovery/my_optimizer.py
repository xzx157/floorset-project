"""Same complete recovery seed set, evaluated sequentially."""
from pathlib import Path
from types import FunctionType,MethodType
import torch
from project.ml.initial_placement.experiments.versions.v125_skip_zero_work.runtime import SpeedOptimizer
from . import legalize as sequential
class MyOptimizer(SpeedOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
        original=self.legalizer.solve.__wrapped__;old=original.__globals__["legalize"]
        legalize=FunctionType(sequential.legalize.__code__,dict(old.__globals__),sequential.legalize.__name__,sequential.legalize.__defaults__)
        function=FunctionType(original.__code__,dict(original.__globals__,legalize=legalize),original.__name__,original.__defaults__,original.__closure__)
        self.legalizer.solve=MethodType(torch.inference_mode()(function),self.legalizer)
