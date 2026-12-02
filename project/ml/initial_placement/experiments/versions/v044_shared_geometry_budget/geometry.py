"""Allocate one timed call to the v020 position and shared-shape optimizers."""

import time

import numpy as np

from ..v020_refined_reference.geometry import valid_layout
from ..v020_refined_reference.neighborhood import refine as refine_shapes
from .polish import polish


# The archived shape solver applies a 10 ms minimum native time limit.
SHAPE_CHECK_RESERVE = .01


def refine_a(problem, layout, neural, quality, deadline, polish_fraction, shape_cap):
    started = time.perf_counter()
    qp_deadline = started + max(0., deadline - started) * polish_fraction
    best, qp_calls = polish(problem, layout, quality, qp_deadline)
    shaped_at = time.perf_counter()
    shape_budget = min(shape_cap, deadline - shaped_at - SHAPE_CHECK_RESERVE)
    shape_late = False
    if shape_budget > 0.:
        candidate, _ = refine_shapes(
            best, problem.area_targets, problem.constraints, problem.target_positions,
            problem.b2b_connectivity, problem.p2b_connectivity, problem.pins_pos,
            shape_budget, neural_rectangles=neural,
        )
        candidate = np.asarray(candidate, dtype=np.float64)
        feasible = valid_layout(candidate, problem.area_targets, problem.constraints, problem.target_positions)
        shape_late = time.perf_counter() > deadline
        if feasible and not shape_late:
            best = candidate
    finished = time.perf_counter()
    return best, {
        "a_calls": 1,
        "qp_calls": qp_calls,
        "qp_seconds": shaped_at - started,
        "shape_calls": int(shape_budget > 0.),
        "shape_seconds": finished - shaped_at if shape_budget > 0. else 0.,
        "shape_late": int(shape_late),
    }
