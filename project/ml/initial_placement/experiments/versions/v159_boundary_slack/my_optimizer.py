"""Penalize actual wall slack during relaxed sparse legalization."""

from functools import partial
import json
from pathlib import Path
import time

import numpy as np

from project.ml.initial_placement.experiments.versions.v158_sparse_projection.my_optimizer import SparseOptimizer
from project.ml.initial_placement.experiments.versions.v158_sparse_projection.projection import project


def wall_cost(flags, shape_index, size):
    """Linear coefficients of the sum of requested wall gaps, up to constants."""
    n = len(flags)
    cost = np.zeros(size)
    for i in np.flatnonzero(flags[:, 4]):
        code = int(flags[i, 4])
        for axis, low, high in ((0, 1, 2), (1, 8, 4)):
            p = i + axis * n
            if code & low:
                cost[p] += 1.
            if code & high:
                cost[p] -= 1.
                cost[size - 2 + axis] += 1.
                if shape_index[i] >= 0:
                    cost[2 * (n + shape_index[i]) + axis] -= 1.
    return cost


class WallPenalty:
    """Add linear terms at solver creation, including any scanline retry."""

    def __init__(self, backend, flags, shape_index, penalty):
        self.DefaultSettings = backend.DefaultSettings
        self.solver = backend.DefaultSolver
        self.flags = flags
        self.shape_index = shape_index
        self.penalty = penalty

    def DefaultSolver(self, matrix, linear, *args):
        extra = wall_cost(self.flags, self.shape_index, len(linear))
        return self.solver(matrix, linear + self.penalty * extra, *args)


def repair(current, areas, flags, known, shape_index, groups, tree, directions,
           quality, contact_hard, boundary_hard, *, backend, row_type, penalty):
    if not boundary_hard:
        backend = WallPenalty(backend, flags, shape_index, penalty)
    return project(current, areas, flags, known, shape_index, groups, tree, directions,
                   quality, contact_hard, boundary_hard, backend, row_type)


class MyOptimizer(SparseOptimizer):
    def __init__(self, verbose=False):
        started = time.perf_counter()
        folder = Path(__file__).resolve().parent
        super().__init__(folder, verbose)
        config = json.loads((folder / "CONFIG.json").read_text(encoding="utf-8"))
        initial = self.legalizer.solve.__wrapped__.__globals__["legalize"].__globals__
        initial["repair"] = partial(repair, penalty=config["boundary_penalty"],
                                    **initial["repair"].keywords)
        self.initialization_seconds = time.perf_counter() - started
