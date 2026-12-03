"""Expose only the final class to official enumeration."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v074_first41 import runtime as implementation

class MyOptimizer(implementation.SeedOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
