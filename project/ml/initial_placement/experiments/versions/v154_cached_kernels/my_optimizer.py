"""Original kernels with persistent, on-host Numba cache enabled."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v142_single_quality17.runtime import SingleQualityOptimizer
from .cache import enable
class MyOptimizer(SingleQualityOptimizer):
    def __init__(self,verbose=False):
        enable()
        super().__init__(Path(__file__).resolve().parent,verbose)
