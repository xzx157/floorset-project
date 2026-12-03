"""Official compatible adaptive geometric work allocation."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v064_adaptive_geometry.adaptive import AdaptiveOptimizer

class MyOptimizer(AdaptiveOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
