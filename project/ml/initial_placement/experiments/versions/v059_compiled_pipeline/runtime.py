"""Private configured execution graph; all original archived modules are untouched."""
import json
import time
from types import FunctionType,MethodType
import numpy as np
import torch
from project.ml.initial_placement.experiments.versions.v050_ecbl_slot_search.my_optimizer import MyOptimizer as Original
from project.ml.initial_placement.experiments.versions.v054_eager_kernels.runtime import build
from project.ml.initial_placement.experiments.versions.v052_compiled_geometry.runtime import fork
from project.ml.initial_placement.experiments.versions.v052_compiled_geometry import kernels as graphs
from project.ml.initial_placement.experiments.versions.v053_compiled_contacts import kernels as contacts
from project.ml.initial_placement.experiments.versions.v054_eager_kernels.kernels import valid_layout


def warmup():
    graphs.warmup()
    r=np.array([[0.,0.,1.,1.],[1.,0.,1.,1.]])
    flags=np.zeros((2,5));flags[:,3]=1
    contacts.group_tree(r,flags,np.zeros((2,2)))
    class Q:groups={3:[np.array([0,1])]}
    contacts.contact_tree(r,Q())
    i=np.array([0,1],dtype=np.int64)
    contacts.scatter_add(np.zeros(2),i,np.ones(2))
    contacts.scatter_add(np.zeros((2,2)),(i,i),np.ones(2))


class ConfiguredOptimizer(Original):
    def __init__(self,folder,verbose=False):
        started=time.perf_counter()
        super().__init__(verbose)
        config=json.loads((folder/'CONFIG.json').read_text())
        warmup()
        legalize,geometry=build()
        # Clone only owned function-global dictionaries, never patch a module.
        conic=fork('v056_sparse_legalization.conic')
        continuous=fork('v059_compiled_pipeline.continuous',ITERATIONS=tuple(config['continuous_iterations']))
        continuous.warmup()
        legalize=fork('v059_compiled_pipeline.legalize',repair=conic.repair,
            optimize=continuous.optimize,group_tree=contacts.group_tree,valid_layout=valid_layout,
            LayoutQuality=legalize.__globals__['LayoutQuality'],START_FACTOR=config['start_factor'],
            CONTACT_ROUNDS=config['contact_rounds']).legalize
        scope=geometry.__globals__
        scope.update(QP_SETUP_SECONDS=config['qp_setup'],QP_SECONDS_PER_BLOCK=config['qp_per_block'],
            EXTRA_SHAPE_SECONDS_PER_BLOCK=config['shape_per_block'],SHAPE_COST_GAP=config['shape_gap'])
        scope['refine_exact'].__globals__.update(EXACT_SECONDS_PER_BLOCK=config['exact_per_block'],MAX_EXACT_PASSES=config['exact_passes'])
        original=self.legalizer.solve.__wrapped__
        function=FunctionType(original.__code__,dict(original.__globals__,legalize=legalize),original.__name__,original.__defaults__,original.__closure__)
        self.legalizer.solve=MethodType(torch.inference_mode()(function),self.legalizer)
        original=Original.solve
        function=FunctionType(original.__code__,dict(original.__globals__,refine_geometry=geometry),original.__name__,original.__defaults__)
        self._configured_solve=MethodType(function,self)
        self._synchronize()
        self.initialization_seconds=time.perf_counter()-started

    def solve(self,block_count,area_targets,b2b_connectivity,p2b_connectivity,pins_pos,constraints,target_positions=None):
        return self._configured_solve(block_count,area_targets,b2b_connectivity,p2b_connectivity,pins_pos,constraints,target_positions)
