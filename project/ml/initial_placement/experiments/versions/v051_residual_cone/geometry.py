"""Try one protected cone solve on remaining contact or boundary violations."""

from dataclasses import dataclass
import time

import numpy as np

from project.ml.layout_refinement.geometry import check_layout, evaluate_soft_constraints

from ..v020_refined_reference.kernels import LayoutQuality
from ..v020_refined_reference.neighborhood import CALIBRATION
from ..v020_refined_reference.polish import quality_bound
from ..v020_refined_reference.proxy import references
from ..v048_exact_geometry.geometry import _optimize
from ..v050_ecbl_slot_search.search import _counts


@dataclass(frozen=True)
class Budget:
    max_seconds: float = .14
    setup_seconds: float = .025
    seconds_per_block: float = .0011
    solve_fraction: float = .055
    minimum_boundary: int = 1
    minimum_residual: int = 2


def _eligible(boundary, grouping, budget):
    return boundary >= budget.minimum_boundary and boundary + grouping >= budget.minimum_residual


def _measure(layout, quality, soft):
    frame = (layout[:, :2] + layout[:, 2:]).max(axis=0) - layout[:, :2].min(axis=0)
    return quality.wire(layout), float(np.prod(frame)), soft.total_soft_violations


def refine(problem, layout, neural, prior_seconds, *, hint=None, budget=Budget()):
    started = time.perf_counter()
    work = {"attempted": False, "accepted": False}
    if (not len(layout) or hint == 0
            or (isinstance(hint, tuple) and not _eligible(hint[0], hint[1], budget))):
        return layout, work | {"seconds": time.perf_counter() - started}
    before = evaluate_soft_constraints(problem, layout)
    if not _eligible(before.boundary_violations, before.grouping_violations, budget):
        return layout, work | {"seconds": time.perf_counter() - started}

    deadline = started + min(budget.max_seconds, budget.solve_fraction * prior_seconds,
                             budget.setup_seconds + budget.seconds_per_block * len(layout))
    if time.perf_counter() >= deadline:
        return layout, work | {"seconds": time.perf_counter() - started}
    a, f = problem.area_targets, problem.constraints
    b, p, pins = problem.b2b_connectivity, problem.p2b_connectivity, problem.pins_pos
    quality = LayoutQuality(a, f, b, p, pins)
    wire, area = references(np.asarray(neural, dtype=np.float64), a, f, b, p, pins, CALIBRATION)
    candidates, status = _optimize(problem, layout, quality, (.98 * wire, .995 * area),
                                   alternate=False, deadline=deadline)
    counts = _counts(before)
    origin = _measure(layout, quality, before)
    best, bound, after_counts = layout, 1., counts
    for candidate in candidates:
        if not check_layout(problem, candidate).is_feasible:
            continue
        after = evaluate_soft_constraints(problem, candidate)
        violations = _counts(after)
        if after.total_soft_violations >= before.total_soft_violations or any(
            a > b for a, b in zip(violations, counts)
        ):
            continue
        ratio = quality_bound(origin, _measure(candidate, quality, after), quality.maximum)
        if ratio < bound:
            best, bound, after_counts = candidate, ratio, violations

    elapsed = time.perf_counter() - started
    work |= {"attempted": True, "status": status, "seconds": elapsed, "soft_before": counts}
    timed_bound = bound * (1. + elapsed / max(prior_seconds, 1e-9)) ** .3
    if best is not layout and timed_bound <= 1.:
        return best, work | {"accepted": True, "soft_after": after_counts, "timed_bound": timed_bound}
    return layout, work | {"soft_after": counts}
