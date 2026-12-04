"""Input-only proxy early exit; all non-exit cases retain the original pipeline."""
import json
import time
from types import FunctionType,MethodType
import numpy as np
from ..v125_skip_zero_work.runtime import SpeedOptimizer

class EarlyOptimizer(SpeedOptimizer):
    def __init__(self,folder,verbose=False):
        super().__init__(folder,verbose)
        cfg=json.loads((folder/'CONFIG.json').read_text())
        original=self._configured_solve.__func__;refine=original.__globals__['refine_geometry'];scope=refine.__globals__
        def adaptive(problem,layout,neural,prior_seconds):
            began=time.perf_counter()
            quality=scope['LayoutQuality'](problem.area_targets,problem.constraints,problem.b2b_connectivity,problem.p2b_connectivity,problem.pins_pos)
            wire,area,soft=scope['primitives'](layout,quality)
            exit_gap=None
            if soft==0:
                rw,ra=scope['references'](np.asarray(neural,dtype=np.float64),problem.area_targets,problem.constraints,problem.b2b_connectivity,problem.p2b_connectivity,problem.pins_pos,scope['CALIBRATION'])
                exit_gap=.5*(max(0.,wire/(.98*rw)-1.)+max(0.,area/(.995*ra)-1.))
                if exit_gap<=cfg['early_gap'] and scope['check_layout'](problem,layout).is_feasible:
                    return layout,dict(geometry_seconds=time.perf_counter()-began,qp_seconds=0.,qp_calls=0,shape_modes=0,shape_seconds=0.,exact=dict(seconds=0.,statuses=[],accepted=0),sweep_seconds=0.,repair=dict(seconds=0.,targets=0,evaluated=0,moves=0,soft_before=0,soft_after=0),fallback=False,proxy_early_exit=True,proxy_gap=exit_gap)
            output,diagnostic=refine(problem,layout,neural,prior_seconds+time.perf_counter()-began)
            diagnostic['proxy_early_exit']=False;diagnostic['proxy_gap']=exit_gap
            diagnostic['geometry_seconds']=time.perf_counter()-began
            return output,diagnostic
        solve=FunctionType(original.__code__,dict(original.__globals__,refine_geometry=adaptive),original.__name__,original.__defaults__)
        self._configured_solve=MethodType(solve,self)
