"""Official entry for combined input-only acceleration policies."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v148_single17_gate06.runtime import CombinedOptimizer
class MyOptimizer(CombinedOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
