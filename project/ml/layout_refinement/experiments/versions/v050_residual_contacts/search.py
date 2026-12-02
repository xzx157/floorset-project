"""Repair residual soft contacts by reinserting a rectangle across orderings."""

from dataclasses import dataclass
import math
import time

import numpy as np

from project.ml.initial_placement.experiments.versions.v020_refined_reference.polish import quality_bound
from project.ml.layout_refinement.geometry import check_layout
from ..v013_calibrated_quality.objective import CalibratedObjective
from ..v048_operator_q.moves import best_insert, energy, measure
from ..v048_operator_q.search import GeometrySearch, OperatorConfig, OperatorResult
from ..v049_axis_slack_q.lp import HIGH_BITS, LOW_BITS
from ..v049_axis_slack_q.search import primitives


@dataclass(frozen=True)
class ContactConfig:
    moves: int = 3
    trials: int = 768
    max_seconds: float = .16

    def __post_init__(self):
        if (any(type(value) is not int or value < 0 for value in (self.moves, self.trials))
                or not math.isfinite(self.max_seconds) or self.max_seconds < 0.):
            raise ValueError("invalid contact search budget")


def fit_range(low, high, size, span, code, axis):
    first, last = max(0., high - span), low + span - size
    if code & LOW_BITS[axis]:
        last = min(last, low)
    if code & HIGH_BITS[axis]:
        first = max(first, high - size)
    return first, last


def free_intervals(first, last, starts, ends):
    if first > last:
        return
    cursor = first
    for index in np.argsort(starts, kind="stable"):
        left, right = starts[index], ends[index]
        if right <= cursor:
            continue
        if left >= cursor:
            yield cursor, min(left, last)
        cursor = max(cursor, right)
        if cursor > last:
            return
    yield cursor, last


class ContactSearch:
    def __init__(self, geometry):
        self.geometry = geometry

    def targets(self, state):
        metrics, layout = state.metrics, state.layout
        flags = self.geometry.problem.constraints
        boundary = metrics.boundary_misses & self.geometry.movable
        center = layout[:, :2] + .5 * layout[:, 2:]
        roles = self.geometry.boundary
        distances = np.column_stack((layout[:, 0] - metrics.low[0],
                                     metrics.high[0] - layout[:, 0] - layout[:, 2],
                                     metrics.high[1] - layout[:, 1] - layout[:, 3],
                                     layout[:, 1] - metrics.low[1]))
        pressure = (distances * roles).sum(axis=1)
        targets = [(int(i), int(flags[i, 4]), ())
                   for i in np.argsort(pressure, kind="stable") if boundary[i]]
        separate = self.geometry.group_links & (metrics.components[:, None] != metrics.components)
        for i in np.flatnonzero(separate.any(axis=1) & self.geometry.movable):
            neighbors = np.flatnonzero(separate[i])
            distances = abs(center[neighbors] - center[i]).sum(axis=1)
            order = np.argsort(distances, kind="stable")[:3]
            targets.append((int(i), 0, tuple(neighbors[order])))
        return targets

    def shapes(self, state, i):
        size = state.layout[i, 2:]
        yield size
        members = self.geometry.mib_members.get(i)
        if members is not None:
            key = self.geometry._shape_key(size)
            if any(j != i and self.geometry._shape_key(state.layout[j, 2:]) == key for j in members):
                return
        if self.geometry.flexible[i]:
            area = self.geometry.problem.area_targets[i]
            for ratio in (.8, 1.25, .64, 1.5625):
                width = size[0] * ratio
                yield np.array([width, area / width])

    def placements(self, layout, target, shape, desired, max_area, deadline, excluded=-1):
        i, code, neighbors = target
        ids = np.arange(len(layout))
        others = layout[(ids != i) & (ids != excluded)]
        low = others[:, :2].min(axis=0)
        far = others[:, :2] + others[:, 2:]
        high = far.max(axis=0)
        for axis in range(2):
            tangent = 1 - axis
            span = max_area / (high[tangent] - low[tangent])
            a, b = fit_range(low[axis], high[axis], shape[axis], span, code, axis)
            if a > b:
                continue
            if neighbors:
                lines = ((normal, j) for j in neighbors
                         for normal in (layout[j, axis] + layout[j, axis + 2],
                                        layout[j, axis] - shape[axis]))
            elif code & (LOW_BITS[axis] | HIGH_BITS[axis]):
                frame = b if code & LOW_BITS[axis] else a
                endpoints = np.unique(np.clip(
                    np.concatenate(([a, b, frame], far[:, axis], others[:, axis] - shape[axis])), a, b))
                near = np.argsort(abs(endpoints - frame), kind="stable")[:4]
                lines = ((point, None) for point in dict.fromkeys([frame, *endpoints[near], a, b]))
            else:
                continue
            for normal, contact in lines:
                if time.perf_counter() >= deadline:
                    return
                if not a <= normal <= b:
                    continue
                occupied = ((far[:, axis] > normal + 1e-10)
                            & (others[:, axis] < normal + shape[axis] - 1e-10))
                span = max(high[axis], normal + shape[axis]) - min(low[axis], normal)
                first, last = fit_range(low[tangent], high[tangent], shape[tangent],
                                        max_area / span, code, tangent)
                if contact is not None:
                    other = layout[contact]
                    margin = min(shape[tangent], other[tangent + 2]) * 1e-4
                    first = max(first, other[tangent] - shape[tangent] + margin)
                    last = min(last, other[tangent] + other[tangent + 2] - margin)
                starts = others[occupied, tangent] - shape[tangent]
                ends = far[occupied, tangent]
                center_target = desired[tangent] - .5 * shape[tangent]
                for left, right in free_intervals(first, last, starts, ends):
                    points = (np.clip(center_target, left, right),
                              np.clip(layout[i, tangent], left, right), left, right)
                    for point in dict.fromkeys(points):
                        yield ((normal, point) if axis == 0 else (point, normal))

    def blockers(self, state, target, desired, shape):
        i, code, neighbors = target
        layout, metrics = state.layout, state.metrics
        center = layout[:, :2] + .5 * layout[:, 2:]
        movable = self.geometry.movable.copy()
        movable[i] = False
        movable[list(neighbors)] = False
        positions = []
        for axis, (lower, upper) in enumerate(zip(LOW_BITS, HIGH_BITS)):
            if code & lower:
                positions.append(layout[:, axis] - metrics.low[axis])
            if code & upper:
                positions.append(metrics.high[axis] - center[:, axis] - .5 * layout[:, axis + 2])
        if positions:
            pressure = np.sum(positions, axis=0)
        else:
            pressure = np.min([abs(center - center[j]).sum(axis=1) for j in neighbors], axis=0)
        pressure += .2 * abs(center - desired[i]).sum(axis=1)
        pressure += np.maximum(shape - layout[:, 2:], 0.).sum(axis=1)
        return [int(j) for j in np.argsort(pressure, kind="stable") if movable[j]][:4]

    def ejections(self, state, targets, shapes, desired, cap, limit, deadline, layout, consider):
        if len(layout) < 3:
            return 0
        score = 0
        for target, menu in zip(targets, shapes):
            i = target[0]
            for shape in menu[:3]:
                mib = self.geometry._mib_after_shape(state, i, *shape)
                for j in self.blockers(state, target, desired, shape):
                    if score >= limit or time.perf_counter() >= deadline:
                        return score
                    points = self.placements(state.layout, target, shape, desired[i], cap, deadline, j)
                    for _, point in zip(range(4), points):
                        if score >= limit or time.perf_counter() >= deadline:
                            return score
                        layout[i, :2], layout[i, 2:] = point, shape
                        width, height = layout[j, 2:]
                        order = np.argsort(layout[:, 0], kind="stable")
                        vacated = np.maximum(0., state.layout[i, :2] + .5 * (state.layout[i, 2:] - layout[j, 2:]))
                        row, _, used = best_insert(
                            layout, j, width, height, vacated, state.metrics.low, state.metrics.high,
                            order, self.geometry.data, mib, np.inf, min(12, limit - score),
                        )
                        if used:
                            layout[j] = row
                            consider(mib)
                            layout[j] = state.layout[j]
                        layout[i] = state.layout[i]
                        score += used
        return score

    def best_repair(self, state, limit, deadline):
        targets = self.targets(state)
        if not targets:
            return state, 0, 0, 0
        layout = state.layout.copy()
        centers = layout[:, :2] + .5 * layout[:, 2:]
        desired = self.geometry._wire_targets(centers)
        before = primitives(state)
        maximum = self.geometry.data.soft_maximum
        cap = before[1] * min(1.12, math.exp(4. / maximum))
        shape_menu = [list(self.shapes(state, i)) for i, _, _ in targets]
        trials = 0
        best = None
        best_key = (1. + 2e-9, math.inf)

        def consider(mib):
            nonlocal best, best_key
            metrics = measure(layout, self.geometry.data)
            after = (metrics.wire, metrics.area, int(metrics.boundary_misses.sum()) + metrics.grouping + mib)
            if after[2] < before[2]:
                key = (quality_bound(before, after, maximum), energy(metrics, self.geometry.data, mib))
                if key < best_key and check_layout(self.geometry.problem, layout).is_feasible:
                    best, best_key = self.geometry.start(layout), key

        for shape_index in range(max(map(len, shape_menu))):
            for target, shapes in zip(targets, shape_menu):
                if shape_index >= len(shapes):
                    continue
                if trials >= limit or time.perf_counter() >= deadline:
                    return (state if best is None else best), trials, len(targets), 0
                i = target[0]
                shape = shapes[shape_index]
                mib = self.geometry._mib_after_shape(state, i, *shape)
                for point in self.placements(state.layout, target, shape, desired[i], cap, deadline):
                    if trials >= limit or time.perf_counter() >= deadline:
                        break
                    layout[i, :2], layout[i, 2:] = point, shape
                    trials += 1
                    consider(mib)
                layout[i] = state.layout[i]
        ejected = 0
        if best is None:
            ejected = self.ejections(state, targets, shape_menu, desired, cap,
                                     limit - trials, deadline, layout, consider)
        return (state if best is None else best), trials + ejected, len(targets), ejected


class ContactRefiner:
    def __init__(self, reference):
        self.reference = reference

    def refine(self, problem, initial, config=ContactConfig()):
        start = time.perf_counter()
        if not problem.block_count:
            return OperatorResult(np.empty((0, 4)), {"trials": 0, "lp_calls": 0},
                                  "residual_contacts/v1")
        if initial.schema_version != 1 or not check_layout(problem, initial.layout).is_feasible:
            raise ValueError("contact refinement requires a hard-feasible InitialPlacement v1")
        geometry = GeometrySearch(problem, CalibratedObjective(problem, self.reference), OperatorConfig())
        search = ContactSearch(geometry)
        state = geometry.start(initial.layout)
        diagnostics = {"initial": primitives(state), "trials": 0, "lp_calls": 0, "passes": []}
        if len(state.layout) > 1:
            for step in range(config.moves):
                remaining = config.moves - step
                now = time.perf_counter()
                seconds = start + config.max_seconds - now
                trials = (config.trials - diagnostics["trials"]) // remaining
                if seconds <= 0. or trials <= 0:
                    break
                result, used, targets, ejected = search.best_repair(state, trials, now + seconds / remaining)
                diagnostics["passes"].append({"targets": targets, "trials": used, "ejection_trials": ejected,
                                              "accepted": result is not state})
                diagnostics["trials"] += used
                if result is state:
                    break
                state = result
        diagnostics.update(best=primitives(state), seconds=time.perf_counter() - start)
        return OperatorResult(state.layout, diagnostics, "residual_contacts/v1")
