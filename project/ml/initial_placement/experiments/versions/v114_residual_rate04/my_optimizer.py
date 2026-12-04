"""Single official class with an input-only residual constraint restart policy."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v111_residual_soft_guard import runtime as implementation
class MyOptimizer(implementation.ResidualOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
