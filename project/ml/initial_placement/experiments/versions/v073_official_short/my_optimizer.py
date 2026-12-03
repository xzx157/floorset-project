"""Expose only one optimizer class to the original official validator."""
from project.ml.initial_placement.experiments.versions.v069_unfrozen_transformer import my_optimizer as implementation

class MyOptimizer(implementation.MyOptimizer):
    pass
