"""Single official entry for reduced continuous relaxation budgets."""
from pathlib import Path
from project.ml.initial_placement.experiments.versions.v083_short_continuous import runtime as implementation
class MyOptimizer(implementation.BudgetOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
