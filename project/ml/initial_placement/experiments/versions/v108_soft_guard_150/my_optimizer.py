"""Single official class; recover all observed soft-constraint residuals."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v106_soft_guard import runtime as implementation
class MyOptimizer(implementation.SoftAwareOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
