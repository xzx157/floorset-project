"""Accelerate fixed-work legalization; preserve the legacy timed refinements."""
import time
from types import FunctionType,MethodType
import torch
from project.ml.initial_placement.experiments.versions.v050_ecbl_slot_search.my_optimizer import MyOptimizer as OriginalOptimizer
from project.ml.initial_placement.experiments.versions.v054_eager_kernels.kernels import warmup,valid_layout
from project.ml.initial_placement.experiments.versions.v053_compiled_contacts.kernels import group_tree
from project.ml.initial_placement.experiments.versions.v052_compiled_geometry.runtime import fork
from project.ml.initial_placement.experiments.versions.v052_compiled_geometry.kernels import reduce_pairs


class MyOptimizer(OriginalOptimizer):
    def __init__(self,verbose=False):
        started=time.perf_counter()
        super().__init__(verbose)
        warmup()
        # Only the fixed-work initial legalizer is accelerated. All deadline-
        # controlled QP, exact, shape and ECBL code stays the original v050 chain.
        conic=fork('v020_refined_reference.conic',reduce_pairs=reduce_pairs)
        legalize=fork('v020_refined_reference.legalize',repair=conic.repair,
                      group_tree=group_tree,valid_layout=valid_layout)
        original=self.legalizer.solve.__wrapped__
        function=FunctionType(original.__code__,dict(original.__globals__,legalize=legalize.legalize),
                              original.__name__,original.__defaults__,original.__closure__)
        self.legalizer.solve=MethodType(torch.inference_mode()(function),self.legalizer)
        self._synchronize()
        self.initialization_seconds=time.perf_counter()-started
