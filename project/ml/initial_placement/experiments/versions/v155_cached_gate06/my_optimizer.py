"""Same numeric algorithm with persistent native-kernel cache enabled."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v148_single17_gate06.runtime import CombinedOptimizer
from project.ml.initial_placement.experiments.versions.v154_cached_kernels.cache import enable
class MyOptimizer(CombinedOptimizer):
    def __init__(self,verbose=False):
        enable()
        super().__init__(Path(__file__).resolve().parent,verbose)
