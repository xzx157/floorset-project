"""Official entry for input-derived geometry early exit."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v132_proxy_exit0.runtime import EarlyOptimizer
class MyOptimizer(EarlyOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
