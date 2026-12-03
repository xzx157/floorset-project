"""Single-class official entry for initial feasibility restart policy."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v080_confidence300 import runtime as implementation

class MyOptimizer(implementation.ConfidenceOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
