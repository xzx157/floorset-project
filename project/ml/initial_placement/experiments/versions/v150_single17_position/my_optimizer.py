"""One extra quality seed; keep both seeds for hard-feasibility recovery."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v142_single_quality17.runtime import SingleQualityOptimizer
class MyOptimizer(SingleQualityOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
