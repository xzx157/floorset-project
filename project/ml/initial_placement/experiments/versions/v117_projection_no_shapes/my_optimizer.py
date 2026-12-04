"""Single official entry; hard geometry checks remain unchanged."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v100_gap_relaxed import runtime as implementation
class MyOptimizer(implementation.ProjectionOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
