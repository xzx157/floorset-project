"""Limit geometry work using live elapsed time and input-only quality estimates."""

import time

import numpy as np

from project.ml.layout_refinement.geometry import check_layout

from ..v020_refined_reference.kernels import LayoutQuality
from ..v020_refined_reference.neighborhood import CALIBRATION, refine as refine_shapes
from ..v020_refined_reference.polish import primitives
from ..v020_refined_reference.proxy import references
from ..v044_shared_geometry_budget.polish import polish
from ..v048_exact_geometry.geometry import refine_exact
from ..v048_exact_geometry.sweep import sweep
from ..v049_timed_contact_repair.repair import repair


QP_SECONDS_PER_BLOCK = .0014
QP_SETUP_SECONDS = .012
EXTRA_SHAPE_SECONDS_PER_BLOCK = .0018
SHAPE_COST_GAP = .007


def _residual(quality, layout):
    wire, area, soft = primitives(layout, quality)
    mib = sum(len({tuple(shape) for shape in np.round(layout[group, 2:], 4)}) - 1
              for group in quality.groups[2])
    return wire, area, soft - mib


def _need_shapes(residual, reference):
    wire, area, soft = residual
    excess = .5 * (max(0., wire / (.98 * reference[0]) - 1.)
                   + max(0., area / (.995 * reference[1]) - 1.))
    return soft > 0 or excess > SHAPE_COST_GAP


def refine(problem, layout, neural, prior_seconds):
    started = time.perf_counter()
    n = problem.block_count
    areas, flags, known = problem.area_targets, problem.constraints, problem.target_positions
    b2b, p2b, pins = problem.b2b_connectivity, problem.p2b_connectivity, problem.pins_pos
    neural = np.asarray(neural, dtype=np.float64)
    quality = LayoutQuality(areas, flags, b2b, p2b, pins)
    reference = references(neural, areas, flags, b2b, p2b, pins, CALIBRATION)
    best, qp_calls = polish(problem, layout, quality, started + QP_SETUP_SECONDS + QP_SECONDS_PER_BLOCK * n)
    qp_seconds = time.perf_counter() - started
    wire, area, soft = primitives(best, quality)
    gap = .5 * (max(0., wire / (.98 * reference[0]) - 1.) + max(0., area / (.995 * reference[1]) - 1.))
    if soft == 0 and gap <= EXACT_GATE:
        exact = dict(seconds=0.,statuses=['proxy_saturated'],accepted=0)
    else:
        best, exact = refine_exact(problem, best, neural, quality)
    shape_modes, shape_seconds = 0, 0.
    if EXTRA_SHAPE_SECONDS_PER_BLOCK > 0 and _need_shapes(_residual(quality, best), reference):
        output, meta = refine_shapes(best, areas, flags, known, b2b, p2b, pins,
                                     EXTRA_SHAPE_SECONDS_PER_BLOCK * n, neural_rectangles=neural)
        shape_modes = len(meta["stages"])
        shape_seconds = meta["seconds"]
        best = np.asarray(output, dtype=np.float64)
    sweep_started = time.perf_counter()
    best = sweep(problem, best, quality)
    sweep_seconds = time.perf_counter() - sweep_started
    best, repaired = repair(problem, best, prior_seconds + time.perf_counter() - started, quality=quality)
    fallback = not check_layout(problem, best).is_feasible
    return (layout if fallback else best), {
        "geometry_seconds": time.perf_counter() - started, "qp_seconds": qp_seconds, "qp_calls": qp_calls,
        "shape_modes": shape_modes, "shape_seconds": shape_seconds, "exact": exact,
        "sweep_seconds": sweep_seconds, "post_qp_proxy_gap": gap, "post_qp_soft": soft, "repair": repaired, "fallback": fallback,
    }
