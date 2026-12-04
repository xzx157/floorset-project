"""Official entry for quality-proxy scheduled exact shape refinement."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v144_exact_gate03.runtime import GateOptimizer
class MyOptimizer(GateOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
