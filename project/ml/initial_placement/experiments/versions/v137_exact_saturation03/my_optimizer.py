"""Official entry for saturation-aware exact refinement."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v135_exact_saturation0.runtime import SaturationOptimizer
class MyOptimizer(SaturationOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
