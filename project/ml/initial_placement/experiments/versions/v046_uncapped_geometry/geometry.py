"""Full v020 geometry with iteration limits and no wall-clock cutoff."""

import math
import time

import clarabel
import numpy as np

from ..v020_refined_reference.geometry import valid_layout
from ..v020_refined_reference.kernels import LayoutQuality
from ..v020_refined_reference.legalize import snap_tree
from ..v020_refined_reference.polish import primitives, quality_bound
from ..v044_shared_geometry_budget.polish import _position_program
from ..v045_measured_geometry_budget.geometry import refine_shapes


def polish(problem, layout, quality):
    """Run the v020 accepted position passes without native solve time limits."""
    n, flags, known = problem.block_count, problem.constraints, problem.target_positions
    best = np.asarray(layout, dtype=np.float64).copy()
    scale = np.sqrt(problem.area_targets.sum())
    wire_reference = max(1e-6, .29732468724250793 * (quality.weights.sum() + quality.pin_weights.sum()) * scale)
    mode = calls = 0
    for _ in range(4):
        program, tree = _position_program(problem, best, quality, (2., .2, 0.)[mode], scale, wire_reference)
        if program is None:
            break
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = 80
        settings.tol_feas = settings.tol_gap_abs = settings.tol_gap_rel = 1e-10
        settings.time_limit = math.inf
        solution = clarabel.DefaultSolver(*program, settings).solve()
        calls += 1
        if str(solution.status) not in ("Solved", "AlmostSolved"):
            break
        if solution.x is None or not np.isfinite(solution.x).all():
            break
        candidate = best.copy()
        grid = 2. ** -24
        candidate[:, :2] = np.maximum(0., np.round(np.asarray(solution.x[:2 * n]).reshape(2, n).T * scale / grid) * grid)
        candidate[flags[:, 1] > 0] = known[flags[:, 1] > 0]
        before = primitives(best, quality)
        winner, winning = None, 1.
        for option in (candidate, snap_tree(candidate, flags, tree)):
            if not valid_layout(option, problem.area_targets, flags, known):
                continue
            after = primitives(option, quality)
            value = quality_bound(before, after, quality.maximum)
            improves = after[0] < before[0] - 1e-10 or after[1] < before[1] - 1e-8 or after[2] < before[2]
            if value <= winning and (value < 1. - 1e-9 or improves):
                winner, winning = option, value
        if winner is not None:
            best = winner
        else:
            mode += 1
            if mode == 3:
                break
    return best, calls


def full_a(problem, layout, neural, quality=None):
    started = time.perf_counter()
    if not problem.block_count:
        return np.empty((0, 4)), {"seconds": 0., "qp_calls": 0, "shape_modes": 0, "shape_accepts": 0}
    if quality is None:
        quality = LayoutQuality(problem.area_targets, problem.constraints, problem.b2b_connectivity,
                                problem.p2b_connectivity, problem.pins_pos)
    positioned, calls = polish(problem, layout, quality)
    final, modes, accepted = refine_shapes(problem, positioned, neural, quality, math.inf)
    return final, {
        "seconds": time.perf_counter() - started, "qp_calls": calls,
        "shape_modes": modes, "shape_accepts": accepted,
    }
