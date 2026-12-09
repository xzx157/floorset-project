"""Reduce legalization assembly and objective work with v156's budgets."""

from pathlib import Path
import time
from types import FunctionType

import numpy as np

from project.ml.initial_placement.experiments.versions.v142_single_quality17.runtime import SingleQualityOptimizer
from project.ml.initial_placement.experiments.versions.v154_cached_kernels.cache import enable
from project.ml.initial_placement.experiments.versions.v157_lean_legalization.conic import repair
from project.ml.initial_placement.experiments.versions.v157_lean_legalization.energy import energy


def _skip_exact(problem, layout, neural, quality):
    return np.asarray(layout, dtype=np.float64).copy(), {"seconds": 0.0, "statuses": [], "accepted": 0}


class MyOptimizer(SingleQualityOptimizer):
    def __init__(self, verbose=False):
        started = time.perf_counter()
        enable()
        super().__init__(Path(__file__).resolve().parent, verbose)
        initial = self.legalizer.solve.__wrapped__.__globals__["legalize"].__globals__
        original = initial["repair"]
        scope = dict(original.__globals__)
        # Keep the selected backend, tolerance and projection-round defaults.
        replacement = FunctionType(repair.__code__, scope, repair.__name__, original.__defaults__)
        scope["repair"] = replacement
        initial["repair"] = replacement

        continuous = initial["optimize"].__globals__
        continuous["energy"] = energy
        continuous["warmup"]()

        geometry = self._configured_solve.__func__.__globals__["refine_geometry"].__globals__
        # v156 has zero exact and shape passes in the frozen configuration.
        geometry["refine_exact"] = _skip_exact
        self.initialization_seconds = time.perf_counter() - started
