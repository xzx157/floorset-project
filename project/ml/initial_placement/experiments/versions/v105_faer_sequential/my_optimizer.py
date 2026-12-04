"""Single official class with an isolated Clarabel linear backend."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v097_clarabel011_qdldl import runtime as implementation
class MyOptimizer(implementation.BackendOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
