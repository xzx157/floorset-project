"""Single official class; retain all recovery starts while shortening relaxation."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v086_half_geometry import runtime as implementation
class MyOptimizer(implementation.GeometryOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
