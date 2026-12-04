"""Official entry with explicit L-BFGS-B history size."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v151_lbfgs_memory10.runtime import MemoryOptimizer
class MyOptimizer(MemoryOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
