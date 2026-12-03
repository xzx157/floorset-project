"""v050 full solve with private compiled graph and feasibility kernels."""
from types import FunctionType
from ..v050_ecbl_slot_search.my_optimizer import MyOptimizer as OriginalOptimizer
from .kernels import warmup
from .runtime import build


class MyOptimizer(OriginalOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        warmup()
        legalize, self._geometry = build()
        original = self.legalizer.solve.__wrapped__
        scope = dict(original.__globals__, legalize=legalize)
        function = FunctionType(original.__code__, scope, original.__name__, original.__defaults__, original.__closure__)
        import torch
        from types import MethodType
        self.legalizer.solve = MethodType(torch.inference_mode()(function), self.legalizer)

    def solve(self, *args, **kwargs):
        # Reuse the original entry's code, with only its geometry dependency replaced.
        original = OriginalOptimizer.solve
        function = FunctionType(original.__code__, dict(original.__globals__, refine_geometry=self._geometry),
                                original.__name__, original.__defaults__)
        return function(self, *args, **kwargs)
