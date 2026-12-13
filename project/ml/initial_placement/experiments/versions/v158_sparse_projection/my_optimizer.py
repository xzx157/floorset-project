"""Keep v142's seed policy, spend geometry work on a joint shape pass."""

from functools import partial
from pathlib import Path
import time

import numpy as np

from project.ml.initial_placement.experiments.versions.v020_refined_reference.neighborhood import boundary_satisfied
from project.ml.initial_placement.experiments.versions.v052_compiled_geometry.kernels import group_components
from project.ml.initial_placement.experiments.versions.v142_single_quality17.runtime import SingleQualityOptimizer
from project.ml.initial_placement.experiments.versions.v154_cached_kernels.cache import enable
from project.ml.initial_placement.experiments.versions.v157_lean_legalization.energy import energy
from project.ml.initial_placement.experiments.versions.v158_sparse_projection.projection import project


def needs_position(layout, flags, quality):
    # Fixed-size translations cannot repair a shared-shape violation.
    return (not boundary_satisfied(layout, flags).all()
            or any(group_components(layout[group]) > 1 for group in quality.groups[3]))


def position_pass(problem, layout, quality, deadline, *, polish):
    if needs_position(layout, problem.constraints, quality):
        return polish(problem, layout, quality, deadline)
    return np.asarray(layout, dtype=np.float64).copy(), 0


class SparseOptimizer(SingleQualityOptimizer):
    def __init__(self, folder, verbose=False):
        started = time.perf_counter()
        enable()
        super().__init__(folder, verbose)
        # These are instance-local function dictionaries constructed by v142.
        initial = self.legalizer.solve.__wrapped__.__globals__["legalize"].__globals__
        geometry = self._configured_solve.__func__.__globals__["refine_geometry"].__globals__
        backend = initial["repair"].__globals__["clarabel"]
        row_type = geometry["refine_exact"].__globals__["ConicRows"]
        initial["repair"] = partial(project, backend=backend, row_type=row_type)
        continuous = initial["optimize"].__globals__
        continuous["energy"] = energy
        continuous["warmup"]()
        geometry["polish"] = partial(position_pass, polish=geometry["polish"])
        self.initialization_seconds = time.perf_counter() - started


class MyOptimizer(SparseOptimizer):
    def __init__(self, verbose=False):
        super().__init__(Path(__file__).resolve().parent, verbose)
