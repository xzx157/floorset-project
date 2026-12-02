"""Strict loading for a planned-budget component forecast; v014 stays frozen."""

from .engine import BUDGET_FEATURES, CAPS
from ..v014_bounded_quality.models import Forest

TARGET = "budgeted_best_component_residual/v1"


def load_model(path):
    model = Forest.load(path, BUDGET_FEATURES)
    if (model.metadata.get("target") != TARGET
            or tuple(model.metadata.get("budget_grid", ())) != CAPS
            or not 0 <= model.metadata.get("blend", -1) <= 1
            or not 0 <= model.metadata.get("risk", -1) <= 1):
        raise ValueError("wrong budget forecast target or configuration")
    return model
