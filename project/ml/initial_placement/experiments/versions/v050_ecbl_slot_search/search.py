"""Try fixed-size ECBL occupant exchanges around unsatisfied constraints."""

from dataclasses import dataclass
from itertools import chain
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import Incompatible
from project.ml.layout_refinement.geometry import check_layout, evaluate_soft_constraints

from ..v020_refined_reference.kernels import LayoutQuality
from ..v020_refined_reference.polish import quality_bound
from ..v049_timed_contact_repair.repair import _boundary_gaps, _connected
from .slots import OVERLAP_TOLERANCE, ReferenceSlots


SIDES = ((0, 1, False), (0, 2, True), (1, 8, False), (1, 4, True))


@dataclass(frozen=True)
class SearchBudget:
    seconds: float = .045
    solve_fraction: float = .035
    target_blocks: int = 8
    trials: int = 48
    perimeter: bool = True
    repartition: bool = True


def _counts(soft):
    return soft.boundary_violations, soft.grouping_violations, soft.mib_violations


def _boundary_position(position, size, code, low, high):
    target = position.copy()
    for axis, bit, upper in SIDES:
        if code & bit:
            target[axis] = high[axis] - size[axis] if upper else low[axis]
    return target


def _contact_positions(preferred, size, peers, lower, upper):
    for peer in peers:
        for axis in (0, 1):
            tangent = 1 - axis
            margin = min(1e-5, .25 * min(size[tangent], peer[2 + tangent]))
            lo = max(lower[tangent], peer[tangent] - size[tangent] + margin)
            hi = min(upper[tangent], peer[tangent] + peer[2 + tangent] - margin)
            if lo > hi:
                continue
            before = peer[axis] - size[axis]
            if before + size[axis] < peer[axis]:
                before = np.nextafter(before, np.inf)
            for side in (before, peer[axis] + peer[2 + axis]):
                if lower[axis] <= side <= upper[axis]:
                    position = preferred.copy()
                    position[axis] = side
                    position[tangent] = np.clip(position[tangent], lo, hi)
                    yield position


def _admissible(layout, moved):
    changed = layout[moved]
    overlap = np.minimum(changed[:, None, :2] + changed[:, None, 2:],
                         layout[None, :, :2] + layout[None, :, 2:])
    overlap -= np.maximum(changed[:, None, :2], layout[None, :, :2])
    overlapping = (overlap > OVERLAP_TOLERANCE).all(axis=2)
    overlapping[np.arange(len(moved)), moved] = False
    return not overlapping.any()


def _target_blocks(problem, quality, layout):
    misses = ((_boundary_gaps(layout) >= 1e-6) & quality.boundary_mask).any(axis=1)
    _, component = _connected(layout, quality)
    peers = {}
    for group in quality.groups[3]:
        if len(set(component[group])) > 1:
            peers.update({int(i): group[component[group] != component[i]] for i in group})
    fixed = problem.constraints[:, 1] != 0
    active = [i for i in range(len(layout)) if not fixed[i] and (misses[i] or i in peers)]
    active.sort(key=lambda i: (not misses[i], problem.area_targets[i], i))
    return active, peers


def _rooms(block, layout, fixed, lower, upper, desired, peers):
    size = layout[block, 2:]
    fit = ((upper - lower) >= size).all(axis=1)
    n = len(layout)
    fit[:n] &= ((upper[block] - lower[block]) >= layout[:, 2:]).all(axis=1) & ~fixed
    fit[block] = False
    rooms = np.flatnonzero(fit)
    if not len(rooms):
        return rooms
    aims = [desired, *_contact_positions(desired, size, peers, np.zeros(2), np.full(2, np.inf))]
    aims = np.asarray(aims)
    lo, hi = lower[rooms, None], upper[rooms, None] - size
    distance = abs(aims - np.clip(aims, lo, hi)).sum(axis=-1).min(axis=1)
    change = abs(np.clip(layout[block, :2], lo[:, 0], hi[:, 0]) - layout[block, :2]).sum(axis=1)
    return rooms[np.lexsort((rooms, change, distance))]


def _exchange_candidates(problem, quality, layout, slots, active, peers, budget, deadline):
    n = len(layout)
    fixed = problem.constraints[:, 1] != 0
    low = layout[:, :2].min(axis=0)
    high = (layout[:, :2] + layout[:, 2:]).max(axis=0)
    lower, upper = slots.with_perimeter(layout) if budget.perimeter else (slots.lower, slots.upper)
    lower = np.maximum(0., lower - OVERLAP_TOLERANCE)
    upper = upper + OVERLAP_TOLERANCE
    for block in active[:budget.target_blocks]:
        if time.perf_counter() >= deadline:
            return
        size = layout[block, 2:]
        desired = _boundary_position(layout[block, :2], size, quality.boundary[block], low, high)
        group = peers.get(block, np.empty(0, dtype=int))
        for room in _rooms(block, layout, fixed, lower, upper, desired, layout[group]):
            if time.perf_counter() >= deadline:
                return
            lo, hi = lower[room], upper[room] - size
            moved = [block]
            candidate = layout.copy()
            if room < n:
                moved.append(int(room))
                other = _boundary_position(layout[room, :2], layout[room, 2:],
                                           quality.boundary[room], low, high)
                candidate[room, :2] = np.clip(other, lower[block], upper[block] - layout[room, 2:])
            options = _contact_positions(desired, size, layout[group[group != room]], lo, hi)
            yielded = set()
            for preferred in chain(options, (np.clip(desired, lo, hi),)):
                key = tuple(preferred)
                if key in yielded:
                    continue
                yielded.add(key)
                candidate[block, :2] = preferred
                kind = "swap" if room < n else "swap_fb"
                if room >= len(slots.lower):
                    kind = "swap_fb_perimeter"
                yield candidate, moved, (kind, block, int(room))


def _repartition_candidates(problem, quality, layout, slots, active, peers, budget, deadline):
    """Exchange two nearby occupied rooms and let their shared divider move."""
    low, high = layout[:, :2], layout[:, :2] + layout[:, 2:]
    frame_low, frame_high = low.min(axis=0), high.max(axis=0)
    fixed = problem.constraints[:, 1] != 0
    for block in active[:budget.target_blocks]:
        if time.perf_counter() >= deadline:
            return
        size = layout[block, 2:]
        desired = _boundary_position(low[block], size, quality.boundary[block], frame_low, frame_high)
        group = peers.get(block, np.empty(0, dtype=int))
        for axis in (0, 1):
            tangent = 1 - axis
            from_near_side = low[block, axis] < low[:, axis]
            gap = np.where(from_near_side, low[:, axis] - high[block, axis],
                           low[block, axis] - high[:, axis])
            across = np.minimum(high[block, tangent], high[:, tangent])
            across -= np.maximum(low[block, tangent], low[:, tangent])
            # Also allow a narrow empty seam between the two occupied rooms.
            neighbours = np.flatnonzero(~fixed & (gap >= -OVERLAP_TOLERANCE)
                                       & (gap < .08 * size[axis]) & (across > 1e-6))
            for other in neighbours[np.argsort(gap[neighbours], kind="stable")[:4]]:
                if time.perf_counter() >= deadline:
                    return
                pair = [block, int(other)]
                box_low = np.minimum(slots.lower[pair].min(axis=0), low[pair].min(axis=0))
                box_high = np.maximum(slots.upper[pair].max(axis=0), high[pair].max(axis=0))
                other_size = layout[other, 2:]
                lo = box_low.copy()
                hi = box_high - size
                other_lo, other_hi = box_low, box_high - other_size
                partner = _boundary_position(low[other], other_size, quality.boundary[other],
                                             frame_low, frame_high)
                partner = np.clip(partner, other_lo, other_hi)
                if from_near_side[other]:
                    partner[axis] = other_lo[axis]
                    lo[axis] = partner[axis] + other_size[axis]
                else:
                    partner[axis] = other_hi[axis]
                    hi[axis] = partner[axis] - size[axis]
                if (lo > hi).any():
                    continue
                candidate = layout.copy()
                options = _contact_positions(desired, size, layout[group[group != other]], lo, hi)
                for preferred in chain(options, (np.clip(desired, lo, hi),)):
                    candidate[block, :2] = preferred
                    candidate[other, :2] = partner
                    yield candidate, pair, ("swap_divider", block, int(other))
                    aligned = np.clip(low[block, tangent], other_lo[tangent], other_hi[tangent])
                    if aligned != partner[tangent]:
                        candidate[other, tangent] = aligned
                        yield candidate, pair, ("swap_divider", block, int(other))


def refine(problem, layout, prior_seconds, *, soft_hint=None, budget=SearchBudget()):
    started = time.perf_counter()
    deadline = started + min(budget.seconds, prior_seconds * budget.solve_fraction)
    stats = {"trials": 0, "feasible": 0, "soft_improvements": 0, "accepted": False, "reason": "no_target"}
    if not len(layout) or soft_hint == 0 or time.perf_counter() >= deadline:
        return layout, stats | {"seconds": time.perf_counter() - started}

    quality = LayoutQuality(problem.area_targets, problem.constraints, problem.b2b_connectivity,
                            problem.p2b_connectivity, problem.pins_pos)
    active, peers = _target_blocks(problem, quality, layout)
    if not active or time.perf_counter() >= deadline:
        return layout, stats | {"seconds": time.perf_counter() - started}
    try:
        slots = ReferenceSlots.from_layout(layout)
    except Incompatible as error:
        return layout, stats | {"reason": str(error), "seconds": time.perf_counter() - started}

    before = evaluate_soft_constraints(problem, layout)
    before_counts = _counts(before)
    area = (layout[:, :2] + layout[:, 2:]).max(axis=0) - layout[:, :2].min(axis=0)
    origin = quality.wire(layout), float(np.prod(area)), before.total_soft_violations
    best, bound, best_counts, action = layout, 1., before_counts, None
    stats.update(reason="no_improvement", slots=len(slots.lower), soft_before=before_counts)
    exchanges = _exchange_candidates(problem, quality, layout, slots, active, peers, budget, deadline)
    if budget.repartition:
        exchanges = chain(_repartition_candidates(problem, quality, layout, slots, active,
                                                   peers, budget, deadline), exchanges)
    for candidate, moved, move in exchanges:
        if time.perf_counter() >= deadline or stats["trials"] >= budget.trials:
            break
        stats["trials"] += 1
        if not _admissible(candidate, moved):
            continue
        stats["feasible"] += 1
        after = evaluate_soft_constraints(problem, candidate)
        after_counts = _counts(after)
        if any(a > b for a, b in zip(after_counts, before_counts)) or (
                after.total_soft_violations == before.total_soft_violations):
            continue
        stats["soft_improvements"] += 1
        area = np.prod((candidate[:, :2] + candidate[:, 2:]).max(axis=0) - candidate[:, :2].min(axis=0))
        values = quality.wire(candidate), float(area), after.total_soft_violations
        new_bound = quality_bound(origin, values, quality.maximum)
        if new_bound < bound:
            best, bound, best_counts, action = candidate.copy(), new_bound, after_counts, move

    hard_ok = best is not layout and check_layout(problem, best).is_feasible
    elapsed = time.perf_counter() - started
    timed_bound = bound * (1. + elapsed / max(prior_seconds, 1e-9)) ** .3
    if hard_ok and timed_bound <= 1.:
        return best, stats | {"seconds": elapsed, "accepted": True, "reason": "accepted", "action": action,
                              "soft_after": best_counts, "timed_bound": timed_bound}
    return layout, stats | {"seconds": elapsed, "soft_after": before_counts}
