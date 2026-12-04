"""Keep exact original iteration limits while exposing quasi-Newton memory."""
import json
from ..v142_single_quality17.runtime import SingleQualityOptimizer

class MemoryOptimizer(SingleQualityOptimizer):
    def __init__(self,folder,verbose=False):
        super().__init__(folder,verbose)
        cfg=json.loads((folder/'CONFIG.json').read_text())
        scope=self.legalizer.solve.__wrapped__.__globals__['legalize'].__globals__['optimize'].__globals__
        original=scope['minimize']
        def minimize(*args,**kwargs):
            kwargs['options']=dict(kwargs['options'],maxcor=cfg['lbfgs_memory'])
            return original(*args,**kwargs)
        scope['minimize']=minimize
