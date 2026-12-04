"""Official solve entry; fixed original checkpoint and hard geometry checks."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v125_skip_zero_work.runtime import SpeedOptimizer
class MyOptimizer(SpeedOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
