"""Keep each timely v020 shape improvement under the assigned deadline."""

import time

import numpy as np

from ..v020_refined_reference.geometry import emit, shared_shapes, valid_layout
from ..v020_refined_reference.kernels import LayoutQuality
from ..v020_refined_reference.legalize import snap_tree
from ..v020_refined_reference.neighborhood import CALIBRATION, neighborhood
from ..v020_refined_reference.polish import contact_tree, primitives, quality_bound
from ..v020_refined_reference.proxy import references
from ..v044_shared_geometry_budget.geometry import SHAPE_CHECK_RESERVE
from ..v044_shared_geometry_budget.polish import polish


def _shape_rank(layout, raw_options, problem, quality, index, original, scale, proxy_cost, deadline):
    before = primitives(layout, quality)
    old_proxy = proxy_cost(before)
    winning = (old_proxy, 1., 0.)
    best = layout
    flags, known = problem.constraints, problem.target_positions
    for raw in raw_options:
        if time.perf_counter() >= deadline:
            break
        candidate = emit(raw * scale, flags, known, index < 0, original)
        tree, _ = contact_tree(candidate, quality)
        for option in (candidate, snap_tree(candidate, flags, tree)):
            if not valid_layout(option, problem.area_targets, flags, known):
                continue
            after = primitives(option, quality)
            bound = quality_bound(before, after, quality.maximum)
            strict = after[0] < before[0] - 1e-9 or after[1] < before[1] - 1e-8 or after[2] < before[2]
            estimated = proxy_cost(after)
            tie_break = np.log(max(after[0], 1e-12) / max(before[0], 1e-12)) + np.log(after[1] / before[1])
            rank = (estimated, bound, tie_break)
            proxy_improvement = estimated < old_proxy - .0005 and after[2] <= before[2]
            if rank < winning and strict and (bound <= 1. or proxy_improvement) and time.perf_counter() < deadline:
                best, winning = option, rank
    return best


def refine_shapes(problem, layout, neural, quality, deadline):
    solver_deadline = deadline - SHAPE_CHECK_RESERVE
    areas, flags, known = problem.area_targets, problem.constraints, problem.target_positions
    b2b, p2b, pins = problem.b2b_connectivity, problem.p2b_connectivity, problem.pins_pos
    scale = np.sqrt(areas.sum())
    area = areas / scale ** 2
    scaled_known = known / scale
    q = LayoutQuality(area, flags, b2b, p2b, pins / scale)
    _, index, groups = shared_shapes(layout, areas, flags, known)
    predicted_wire, predicted_area = references(np.asarray(neural, dtype=np.float64),
                                                  areas, flags, b2b, p2b, pins, CALIBRATION)

    def proxy_cost(metrics):
        wire, area, soft = metrics
        gap = max(0., wire / (predicted_wire * .98) - 1.) + max(0., area / (predicted_area * .995) - 1.)
        return (1. + .5 * gap) * np.exp(2. * soft / quality.maximum)

    best = layout
    attempts = 0
    accepted = 0
    for mode in (0, 2, 7, 6, 4, 3, 1, 5):
        if time.perf_counter() >= solver_deadline:
            break
        r = best / scale
        mib = sum(len({tuple(x) for x in np.round(best[members, 2:], 4)}) - 1 for members in quality.groups[2])
        bounds = np.prod((r[:, :2] + r[:, 2:]).max(axis=0) - r[:, :2].min(axis=0))
        outputs, _ = neighborhood(
            r, area, flags, scaled_known, index, groups, q, mode, solver_deadline, mib,
            wire_cap=max(q.wire(r), predicted_wire * .96 / scale),
            area_cap=max(float(bounds), predicted_area * .985 / scale ** 2),
        )
        attempts += 1
        if not outputs and mode in (0, 1, 3, 4) and time.perf_counter() < solver_deadline:
            latent, _ = neighborhood(r, area, flags, scaled_known, index, groups, q, mode,
                                     solver_deadline, mib, relaxed_shapes=True)
            if latent and time.perf_counter() < solver_deadline:
                outputs, _ = neighborhood(latent[-1], area, flags, scaled_known, index, groups, q, mode,
                                          solver_deadline, mib, reference=r)
        winner = _shape_rank(best, outputs, problem, quality, index, layout, scale, proxy_cost, deadline)
        if winner is not best:
            best = winner
            accepted += 1
    return best, attempts, accepted


def refine_a(problem, layout, neural, quality, deadline, polish_fraction, shape_cap):
    started = time.perf_counter()
    qp_deadline = started + max(0., deadline - started) * polish_fraction
    best, qp_calls = polish(problem, layout, quality, qp_deadline)
    shaped_at = time.perf_counter()
    shape_deadline = min(deadline, shaped_at + shape_cap)
    attempted = shape_deadline - shaped_at > SHAPE_CHECK_RESERVE
    attempts = accepted = 0
    if attempted:
        best, attempts, accepted = refine_shapes(problem, best, neural, quality, shape_deadline)
    finished = time.perf_counter()
    return best, {
        "a_calls": 1, "qp_calls": qp_calls, "qp_seconds": shaped_at - started,
        "shape_calls": int(attempted), "shape_seconds": finished - shaped_at if attempted else 0.,
        "shape_modes": attempts, "shape_accepts": accepted, "shape_late": int(attempted and finished > deadline),
    }
