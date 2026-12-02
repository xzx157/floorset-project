"""Bounded rectangle neighborhoods and scoring on their realized geometry."""

from typing import NamedTuple

import numpy as np
from numba import njit


class KernelData(NamedTuple):
    boundary: np.ndarray
    group_pairs: np.ndarray
    group_maximum: int
    wire_a: np.ndarray
    wire_b: np.ndarray
    wire_weight: np.ndarray
    pin_blocks: np.ndarray
    pin_xy: np.ndarray
    pin_weight: np.ndarray
    wire_reference: float
    area_reference: float
    soft_maximum: int


class Metrics(NamedTuple):
    wire: float
    area: float
    low: np.ndarray
    high: np.ndarray
    boundary_misses: np.ndarray
    components: np.ndarray
    grouping: int


@njit(cache=True)
def _root(parents, index):
    while index != parents[index]:
        parents[index] = parents[parents[index]]
        index = parents[index]
    return index


@njit(cache=True)
def measure(layout, data):
    n = len(layout)
    low = layout[0, :2].copy()
    high = low + layout[0, 2:]
    far = layout[:, :2] + layout[:, 2:]
    centers = layout[:, :2] + .5 * layout[:, 2:]
    for i in range(1, n):
        for axis in range(2):
            low[axis] = min(low[axis], layout[i, axis])
            high[axis] = max(high[axis], far[i, axis])
    misses = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        code = data.boundary[i]
        misses[i] = bool(
            (code & 1 and layout[i, 0] - low[0] >= 1e-6)
            or (code & 2 and high[0] - far[i, 0] >= 1e-6)
            or (code & 4 and high[1] - far[i, 1] >= 1e-6)
            or (code & 8 and layout[i, 1] - low[1] >= 1e-6)
        )
    parents = np.arange(n)
    grouping = data.group_maximum
    for i, j in data.group_pairs:
        dx = min(far[i, 0], far[j, 0]) - max(layout[i, 0], layout[j, 0])
        dy = min(far[i, 1], far[j, 1]) - max(layout[i, 1], layout[j, 1])
        if dx >= 0 and dy >= 0 and (dx > 0 or dy > 0):
            a, b = _root(parents, i), _root(parents, j)
            if a != b:
                parents[a] = b
                grouping -= 1
    for i in range(n):
        parents[i] = _root(parents, i)
    wire = 0.
    for k in range(len(data.wire_a)):
        i, j = data.wire_a[k], data.wire_b[k]
        wire += data.wire_weight[k] * (
            abs(centers[i, 0] - centers[j, 0]) + abs(centers[i, 1] - centers[j, 1])
        )
    for k in range(len(data.pin_blocks)):
        i = data.pin_blocks[k]
        wire += data.pin_weight[k] * (
            abs(data.pin_xy[k, 0] - centers[i, 0]) + abs(data.pin_xy[k, 1] - centers[i, 1])
        )
    area = (high[0] - low[0]) * (high[1] - low[1])
    return Metrics(wire, area, low, high, misses, parents, grouping)


@njit(cache=True)
def energy(metrics, data, mib):
    wire = metrics.wire / data.wire_reference
    area = metrics.area / data.area_reference
    gap = .5 * (max(0., wire - 1.) + max(0., area - 1.))
    relative = (metrics.boundary_misses.sum() + metrics.grouping + mib) / data.soft_maximum
    return np.log1p(gap) + 2. * relative + .02 * np.log1p(wire + area)


@njit(cache=True)
def best_insert(layout, block, width, height, desired, low, high, order, data,
                mib, current_energy, trial_limit):
    """Scan near the target rows and evaluate three points per free interval."""
    old = layout[block].copy()
    winner = old.copy()
    best = current_energy
    # A separate score budget bounds the interval samples. The row shortlist
    # includes the old position, the target and both current frame edges.
    rows = np.empty(4 * len(layout) + 7)
    rows[:7] = np.array([desired[1], old[1], low[1], high[1] - height, 0., high[1],
                        old[1] + old[3] - height])
    count = 7
    for i in range(len(layout)):
        if i != block:
            y, top = layout[i, 1], layout[i, 1] + layout[i, 3]
            rows[count:count + 4] = np.array([top, y - height, y, top - height])
            count += 4
    nearest = np.unique(rows[:count])
    nearest = nearest[nearest >= 0.]
    nearest = nearest[np.argsort(np.abs(nearest - desired[1]), kind="mergesort")]
    rows = np.unique(np.concatenate((rows[:7], nearest[:10])))
    rows = rows[np.argsort(np.abs(rows - desired[1]), kind="mergesort")]
    trials = 0
    layout[block, 2] = width
    layout[block, 3] = height
    for y in rows:
        if y < 0. or trials >= trial_limit:
            continue
        cursor = 0.
        for k in range(len(order) + 1):
            if trials >= trial_limit:
                break
            obstacle = k < len(order)
            if obstacle:
                j = order[k]
                if j == block:
                    continue
                ox, oy, ow, oh = layout[j]
                if min(y + height, oy + oh) - max(y, oy) <= 1e-9:
                    continue
                limit = ox - width
            else:
                limit = max(cursor, high[0], desired[0])
            if limit >= cursor - 1e-9:
                limit = max(cursor, limit)
                preferred = min(limit, max(cursor, desired[0]))
                # A span endpoint is evaluated only once even when projection clips.
                for choice in range(3):
                    if choice == 0:
                        x = preferred
                    elif choice == 1 and cursor != preferred:
                        x = cursor
                    elif choice == 2 and obstacle and limit != cursor and limit != preferred:
                        x = limit
                    else:
                        continue
                    if trials >= trial_limit:
                        break
                    if x == old[0] and y == old[1] and width == old[2] and height == old[3]:
                        continue
                    layout[block, 0] = x
                    layout[block, 1] = y
                    trials += 1
                    score = energy(measure(layout, data), data, mib)
                    if score < best - 1e-12:
                        best = score
                        winner = layout[block].copy()
            if obstacle:
                cursor = max(cursor, ox + ow)
    layout[block] = old
    return winner, best, trials


@njit(cache=True)
def _overlaps(layout, block):
    x, y, w, h = layout[block]
    for j in range(len(layout)):
        if j == block:
            continue
        a, b, c, d = layout[j]
        if min(x + w, a + c) - max(x, a) > 1e-6 and min(y + h, b + d) - max(y, b) > 1e-6:
            return True
    return False


@njit(cache=True)
def best_swap(layout, pairs, data, mib, current_energy):
    best = current_energy
    winner = (-1, -1)
    scored = 0
    for i, j in pairs:
        first = layout[i, :2].copy()
        second = layout[j, :2].copy()
        layout[i, :2] = second
        layout[j, :2] = first
        if not _overlaps(layout, i) and not _overlaps(layout, j):
            scored += 1
            score = energy(measure(layout, data), data, mib)
            if score < best - 1e-12:
                best, winner = score, (i, j)
        layout[i, :2] = first
        layout[j, :2] = second
    return winner, scored


def warmup():
    layout = np.array([[0., 0., 1., 1.], [1., 0., 1., 1.]])
    ids = np.array([0], dtype=np.int64)
    weights = np.array([1.])
    data = KernelData(np.array([1, 2], dtype=np.int64), np.array([[0, 1]], dtype=np.int64),
                      1, ids, ids + 1, weights, ids, np.zeros((1, 2)), weights, 1., 2., 3)
    stats = measure(layout, data)
    start = energy(stats, data, 0)
    best_insert(layout, 0, 1., 1., np.zeros(2), stats.low, stats.high,
                np.array([0, 1], dtype=np.int64), data, 0, start, 4)
    best_swap(layout, data.group_pairs, data, 0, start)
