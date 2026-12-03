"""Accelerate fixed-work legalization; preserve the legacy timed refinements."""
import time
from types import FunctionType,MethodType
import torch
from ..v050_ecbl_slot_search.my_optimizer import MyOptimizer as OriginalOptimizer
from ..v054_eager_kernels.kernels import warmup,valid_layout
from ..v053_compiled_contacts.kernels import group_tree
from ..v052_compiled_geometry.runtime import fork
from ..v052_compiled_geometry.kernels import reduce_pairs


class MyOptimizer(OriginalOptimizer):
    def __init__(self,verbose=False):
        started=time.perf_counter()
        super().__init__(verbose)
        warmup()
        # Only the fixed-work initial legalizer is accelerated. All deadline-
        # controlled QP, exact, shape and ECBL code stays the original v050 chain.
        conic=fork('v056_sparse_legalization.conic',reduce_pairs=reduce_pairs)
        legalize=fork('v020_refined_reference.legalize',repair=conic.repair,
                      group_tree=group_tree,valid_layout=valid_layout)
        original=self.legalizer.solve.__wrapped__
        function=FunctionType(original.__code__,dict(original.__globals__,legalize=legalize.legalize),
                              original.__name__,original.__defaults__,original.__closure__)
        self.legalizer.solve=MethodType(torch.inference_mode()(function),self.legalizer)
        self._synchronize()
        self.initialization_seconds=time.perf_counter()-started
