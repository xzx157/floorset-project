"""Close soft-constraint gaps with shortest paths in a separation graph."""

import math
import time

from numba import njit
import numpy as np

from ..v020_refined_reference.geometry import valid_layout
from ..v020_refined_reference.kernels import LayoutQuality
from ..v020_refined_reference.legalize import snap_tree
from ..v020_refined_reference.polish import contact_tree, primitives, quality_bound


GRID = 2. ** -24
BOUNDARY_TOLERANCE = 1e-6
MAX_TARGETS = 12
MAX_ROUNDS = 2
MAX_SECONDS = .045
MAX_SOLVE_FRACTION = .035


@njit(cache=False)
def _shortest(slack, source):
    """Dense Dijkstra, including zero-slack arcs for exact contacts."""
    count = len(slack)
    distance = np.full(count, np.inf)
    remaining = np.ones(count, dtype=np.bool_)
    distance[source] = 0.
    for _ in range(count):
        node, best = -1, np.inf
        for i in range(count):
            if remaining[i] and distance[i] < best:
                node, best = i, distance[i]
        if node < 0:
            break
        remaining[node] = False
        for i in range(count):
            candidate = best + slack[node, i]
            if candidate < distance[i]:
                distance[i] = candidate
    return distance


def warmup():
    _shortest(np.array([[np.inf, 0.], [np.inf, np.inf]]), 0)


def _boundary_gaps(layout):
    low = layout[:, :2].min(axis=0)
    high = (layout[:, :2] + layout[:, 2:]).max(axis=0)
    return np.column_stack((layout[:, 0] - low[0], high[0] - layout[:, 0] - layout[:, 2],
                            high[1] - layout[:, 1] - layout[:, 3], layout[:, 1] - low[1]))


def _connected(layout, quality):
    tree, joined = contact_tree(layout, quality)
    tree = tree[np.asarray(joined, dtype=bool)]
    component = np.arange(len(layout))
    for i, j in tree:
        component[component == component[j]] = component[i]
    return tree, component


class Axis:
    def __init__(self, axis, layout, flags, tree):
        self.axis = axis
        self.layout = layout
        self.size = size = layout[:, 2 + axis]
        self.fixed = flags[:, 1] > 0
        n = len(layout)
        self.position = x = np.r_[layout[:, axis], layout[:, axis].min(),
                                  (layout[:, axis] + size).max()]
        y = layout[:, 1 - axis]
        far = y + layout[:, 3 - axis]
        transverse = np.minimum(far[:, None], far) - np.maximum(y[:, None], y)
        i, j = np.nonzero(np.triu(transverse > 0., k=1))
        swap = x[i] > x[j]
        first, second = np.where(swap, j, i), np.where(swap, i, j)

        slack = np.full((n + 2, n + 2), np.inf)
        slack[first, second] = np.maximum(0., x[second] - x[first] - size[first])
        slack[n, :n] = x[:n] - x[n]
        slack[:n, n + 1] = np.maximum(0., x[n + 1] - x[:n] - size)
        low_bit, high_bit = (1, 2) if axis == 0 else (8, 4)
        left = ((flags[:, 4] & low_bit) != 0) & (slack[n, :n] < BOUNDARY_TOLERANCE)
        right = ((flags[:, 4] & high_bit) != 0) & (slack[:n, n + 1] < BOUNDARY_TOLERANCE)
        # A zero-slack pair keeps the current distance to a satisfied side.
        slack[n, np.flatnonzero(left)] = slack[np.flatnonzero(left), n] = 0.
        slack[np.flatnonzero(right), n + 1] = slack[n + 1, np.flatnonzero(right)] = 0.
        for i, j in tree:
            if transverse[i, j] > 0.:
                a, b = (i, j) if x[i] <= x[j] else (j, i)
                slack[a, b] = slack[b, a] = 0.
            else:
                overlap = min(x[i] + size[i], x[j] + size[j]) - max(x[i], x[j])
                margin = min(.5 * overlap, 4 * GRID)
                slack[j, i] = min(slack[j, i], max(0., x[i] + size[i] - x[j] - margin))
                slack[i, j] = min(slack[i, j], max(0., x[j] + size[j] - x[i] - margin))
        self.slack, self.reverse = slack, np.ascontiguousarray(slack.T)
        self.distances = {}

    def _from(self, node, reverse):
        key = (node, reverse)
        if key not in self.distances:
            self.distances[key] = _shortest(self.reverse if reverse else self.slack, node)
        return self.distances[key]

    def close(self, first, second, separation):
        """Force one difference to equal its target by pushing both directions."""
        n = len(self.layout)
        x = self.position
        gap = x[second] - x[first] - separation
        if abs(gap) <= 1e-10:
            return (self.layout,)
        if gap < 0.:
            return ()
        forward = self._from(first, False)
        if forward[second] < gap - 1e-9:
            return ()
        backward = self._from(second, True)
        positive = min(gap, forward[:n][self.fixed].min(initial=np.inf))
        negative = min(gap, backward[:n][self.fixed].min(initial=np.inf),
                       (x[:n] + backward[:n]).min())
        lower = gap - negative
        if positive < lower - 1e-9:
            return ()

        # The two propagation cones can overlap only at zero shift. Every
        # intermediate seam between the feasible extremes respects the graph.
        splits = (float(np.clip(np.round(.5 * (lower + positive) / GRID) * GRID, lower, positive)),
                  lower, positive)
        output = []
        for split in dict.fromkeys(splits):
            shift = np.maximum(split - forward[:n], 0.) - np.maximum(gap - split - backward[:n], 0.)
            movable = (~self.fixed) & (abs(shift) > 1e-10)
            candidate = self.layout.copy()
            candidate[movable, self.axis] = np.maximum(
                0., np.round((x[:n][movable] + shift[movable]) / GRID) * GRID,
            )
            output.append(candidate)
        return tuple(output)


def _targets(layout, flags, gaps, quality, component):
    n = len(layout)
    targets = []
    for i in np.flatnonzero(((gaps >= BOUNDARY_TOLERANCE) & quality.boundary_mask).any(axis=1)):
        steps, distance = [], 0.
        for column, axis, upper in ((0, 0, False), (1, 0, True), (2, 1, True), (3, 1, False)):
            if gaps[i, column] < BOUNDARY_TOLERANCE or not quality.boundary_mask[i, column]:
                continue
            if upper:
                steps.append((axis, int(i), n + 1, layout[i, axis + 2]))
            else:
                steps.append((axis, n, int(i), 0.))
            distance += gaps[i, column]
        targets.append((distance, tuple(steps), None))

    low, high = layout[:, :2], layout[:, :2] + layout[:, 2:]
    for members in quality.groups[3]:
        for offset, i in enumerate(members):
            for j in members[offset + 1:]:
                if component[i] == component[j] or (flags[i, 1] and flags[j, 1]):
                    continue
                for axis in (0, 1):
                    a, b = (int(i), int(j)) if low[i, axis] <= low[j, axis] else (int(j), int(i))
                    gap = low[b, axis] - high[a, axis]
                    if gap < -1e-10:
                        continue
                    other = 1 - axis
                    c, d = (a, b) if low[a, other] <= low[b, other] else (b, a)
                    steps = []
                    overlap = min(high[a, other], high[b, other]) - max(low[a, other], low[b, other])
                    if overlap <= 0.:
                        margin = .01 * min(layout[c, other + 2], layout[d, other + 2])
                        steps.append((other, c, d, layout[c, other + 2] - margin))
                        gap += low[d, other] - high[c, other] + margin
                    steps.append((axis, a, b, layout[a, axis + 2]))
                    targets.append((gap, tuple(steps), (a, b)))
    return sorted(targets, key=lambda target: target[0])


def _propose(layout, flags, tree, axes, steps, deadline):
    agenda = (layout,)
    for axis, first, second, separation in steps:
        options = []
        for current in agenda:
            if time.perf_counter() >= deadline:
                return ()
            if current is layout:
                if axis not in axes:
                    axes[axis] = Axis(axis, layout, flags, tree)
                graph = axes[axis]
            else:
                graph = Axis(axis, current, flags, tree)
            options.extend(graph.close(first, second, separation))
        agenda = tuple(options[:3])
    return agenda


def repair(problem, layout, prior_seconds, *, quality=None):
    started = time.perf_counter()
    deadline = started + min(MAX_SECONDS, prior_seconds * MAX_SOLVE_FRACTION)
    areas, flags, known = problem.area_targets, problem.constraints, problem.target_positions
    if quality is None:
        quality = LayoutQuality(areas, flags, problem.b2b_connectivity, problem.p2b_connectivity, problem.pins_pos)
    origin = primitives(layout, quality)
    best, values = layout, origin
    evaluated = attempted = moves = 0

    for _ in range(MAX_ROUNDS):
        if not values[2] or time.perf_counter() >= deadline:
            break
        gaps = _boundary_gaps(best)
        tree, component = _connected(best, quality)
        targets = _targets(best, flags, gaps, quality, component)
        axes = {}
        winner, winning, bound = best, values, 1.
        for _, steps, bridge in targets[:MAX_TARGETS]:
            if time.perf_counter() >= deadline:
                break
            attempted += 1
            candidates = _propose(best, flags, tree, axes, steps, deadline)
            contacts = tree if bridge is None else np.vstack((tree, bridge))
            for raw in candidates:
                if time.perf_counter() >= deadline:
                    break
                # Snap dyadic-coordinate contacts that a fixed anchor makes
                # inexact at floating-point roundoff.
                candidate = snap_tree(raw, flags, contacts) if len(contacts) else raw
                evaluated += 1
                if not valid_layout(candidate, areas, flags, known):
                    continue
                after = primitives(candidate, quality)
                if after[2] >= values[2]:
                    continue
                ratio = quality_bound(origin, after, quality.maximum)
                if ratio < bound:
                    winner, winning, bound = candidate, after, ratio
        if winner is best:
            break
        best, values = winner, winning
        moves += 1

    elapsed = time.perf_counter() - started
    ratio = quality_bound(origin, values, quality.maximum)
    timed_bound = ratio * (1. + elapsed / max(prior_seconds, 1e-9)) ** .3
    accepted = moves > 0 and timed_bound <= 1.
    return (best if accepted else layout), {
        "seconds": elapsed, "targets": attempted, "evaluated": evaluated,
        "moves": moves if accepted else 0, "soft_before": origin[2],
        "soft_after": values[2] if accepted else origin[2],
        "timed_bound": timed_bound if accepted else None,
    }
