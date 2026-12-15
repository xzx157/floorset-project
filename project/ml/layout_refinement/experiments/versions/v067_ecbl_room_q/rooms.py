"""Local edits to the real and false rooms of an embedded ECBL."""

from dataclasses import dataclass

import numpy as np

from project.ml.initial_placement.experiments.versions.v020_refined_reference.neighborhood import (
    boundary_satisfied,
)
from project.ml.initial_placement.experiments.versions.v050_ecbl_slot_search.search import SIDES


EPS = 1.e-6
BITS = ((1, 2), (8, 4))


@dataclass(frozen=True)
class Action:
    block: int
    room: int
    axis: int
    far: bool
    face: float
    peer: int


def _faces(i, x, top, code, missed, peers, lo, hi):
    if missed:
        for u, bit, far in SIDES:
            if code & bit:
                yield u, far, float(hi[u] if far else lo[u]), -1
    for peer in peers:
        for u in (0, 1):
            yield u, True, float(x[peer, u]), int(peer)
            yield u, False, float(top[peer, u]), int(peer)


def menu(problem, x, slots, active, peers, q, limit=96):
    """An action chooses a real or false host at a requested wall or group seam."""
    n = len(x)
    flags = problem.constraints
    top = x[:, :2] + x[:, 2:]
    lo, hi = x[:, :2].min(0), top.max(0)
    span = hi - lo
    sizes = slots.upper - slots.lower
    usable = (sizes > EPS).all(1)
    usable[:n] &= flags[:, 1] == 0
    good = boundary_satisfied(x, flags)
    records = []
    for i in active[:10]:
        for u, far, face, peer in _faces(i, x, top, q.boundary[i], not good[i],
                                          peers.get(i, ()), lo, hi):
            t = 1 - u
            edge = slots.upper[:, u] if far else slots.lower[:, u]
            mask = usable & (abs(edge - face) <= 2 * EPS)
            if peer >= 0:
                mask &= (slots.lower[:, t] < top[peer, t] - EPS)
                mask &= (slots.upper[:, t] > x[peer, t] + EPS)
            mask[i] = False
            for r in np.flatnonzero(mask):
                real = r < n
                a = sizes[r, u] / x[i, u + 2]
                b = sizes[r, t] / x[i, t + 2]
                distance = abs(slots.lower[r] - x[i, :2]) / span
                near = np.maximum(0., np.maximum(slots.lower[r] - top[i], x[i, :2] - slots.upper[r]))
                side = int(bool(q.boundary[i] & BITS[t][0])) - int(bool(q.boundary[i] & BITS[t][1]))
                corner_gap = (slots.lower[r, t] - lo[t] if side == 1 else
                              hi[t] - slots.upper[r, t] if side == -1 else 0.)
                c = corner_gap / span[t]
                locked = flags[i, 0] != 0 or flags[i, 2] != 0
                wall_loss = real and q.boundary[r] != 0 and good[r]
                group_risk = real and flags[r, 3] > 0
                tight = near.max() <= 2 * EPS
                delta = abs(np.log(a * b))
                features = [
                    real, peer >= 0, far, u, not good[i], locked, flags[i, 3] > 0,
                    real and (flags[r, 0] != 0 or flags[r, 2] != 0), wall_loss, group_risk,
                    tight, c, min(a, 3.), min(b, 3.), min(a * b, 3.),
                    min(delta, 4.), a >= .99999 and b >= .99999, distance[u], distance[t],
                    x[i, u + 2] / span[u], x[i, t + 2] / span[t], 1. / q.maximum,
                    (near / span).sum(), side != 0,
                ]
                # The deterministic control favors short, compatible exchanges.
                rank = (2. * c + .45 * distance.sum() + .18 * min(delta, 4.)
                        + .5 * wall_loss + .25 * group_risk + .25 * real - .20 * tight)
                records.append((rank, Action(i, int(r), u, far, face, peer), features))
    records.sort(key=lambda row: row[0])
    chosen = records[:limit]
    return [a for _, a, _ in chosen], np.asarray([f for _, _, f in chosen], dtype=float)


def _expand(lower, upper, low, high, lo, hi, first):
    """Merge vacant strips around a seed room, preserving all other real rooms."""
    a, b = np.maximum(lower, lo), np.minimum(upper, hi)
    for u in (first, 1 - first):
        t = 1 - u
        across = (low[:, t] < b[t] - EPS) & (high[:, t] > a[t] + EPS)
        a[u] = high[across & (high[:, u] <= a[u] + EPS), u].max(initial=lo[u])
        b[u] = low[across & (low[:, u] >= b[u] - EPS), u].min(initial=hi[u])
    return a, b


def _fit(problem, x, i, space, axis):
    if (space <= 0.).any():
        return None
    old = x[i, 2:]
    if problem.constraints[i, 0] or problem.constraints[i, 2]:
        return old if (old <= space + 1.e-8).all() else None
    area = problem.area_targets[i] * .99001
    if space[0] * space[1] < area:
        return None
    t = 1 - axis
    shape = old.copy()
    shape[axis] = max(area / space[t], min(space[axis], old[axis]))
    shape[t] = area / shape[axis]
    return shape


def _median(q, x, i):
    """Unconstrained minimizer of the one-block Manhattan wire LP."""
    first, second = q.first == i, q.second == i
    pins = q.pin_modules == i
    others = np.concatenate((q.second[first], q.first[second]))
    w = np.concatenate((q.weights[first], q.weights[second], q.pin_weights[pins]))
    if not len(w):
        return x[i, :2] + x[i, 2:] / 2.
    centers = np.vstack((x[others, :2] + x[others, 2:] / 2., q.pin_coordinates[pins]))
    order = centers.argsort(axis=0, kind="stable")
    pick = (w[order].cumsum(0) >= w.sum() * .5).argmax(0)
    return centers[order[pick, (0, 1)], (0, 1)]


def _place(q, x, i, size, lower, upper, lo, hi, action=None):
    """Fix contact equalities before optimizing the remaining room offsets."""
    a, b = lower.copy(), upper - size
    if action is not None:
        u, t = action.axis, 1 - action.axis
        p = action.face - size[u] if action.far else action.face
        a[u], b[u] = max(a[u], p), min(b[u], p)
        k = action.peer
        if k >= 0:
            a[t] = max(a[t], x[k, t] - size[t] + 1.e-5)
            b[t] = min(b[t], x[k, t] + x[k, t + 2] - 1.e-5)
    for u, (near, far) in enumerate(BITS):
        if q.boundary[i] & near and abs(a[u] - lo[u]) < EPS:
            b[u] = a[u]
        if q.boundary[i] & far and abs(b[u] + size[u] - hi[u]) < EPS:
            a[u] = b[u]
    if (a > b + 1.e-8).any():
        return False
    x[i, :2] = np.clip(_median(q, x, i) - size / 2., a, np.maximum(a, b))
    x[i, 2:] = size
    return True


def decode(problem, x, slots, q, action):
    """Merge FBs, then insert, exchange or split the two occupants' rooms."""
    i, r, u = action.block, action.room, action.axis
    occupied = r < len(x)
    fixed = np.ones(len(x), dtype=bool)
    fixed[i] = False
    if occupied:
        fixed[r] = False
    low, high = x[:, :2], x[:, :2] + x[:, 2:]
    lo, hi = low.min(0), high.max(0)
    others = low[fixed], high[fixed]
    base = slots.lower[r], slots.upper[r]
    for first in (u, 1 - u):
        a, b = _expand(*base, *others, lo, hi, first)
        if action.far:
            b[u] = action.face
        else:
            a[u] = action.face
        size = _fit(problem, x, i, b - a, u)
        if size is None:
            continue
        out = x.copy()
        if not _place(q, out, i, size, a, b, lo, hi, action):
            continue
        if not occupied:
            return out, "insert_fb"
        # The displaced block can use the vacated source or a residual slice.
        left, right = out[i, :2], out[i, :2] + size
        seeds = [(slots.lower[i], slots.upper[i], "exchange")]
        for axis in (u, 1 - u):
            end = b.copy()
            end[axis] = left[axis]
            begin = a.copy()
            begin[axis] = right[axis]
            seeds.extend(((a, end, "split"), (begin, b, "split")))
        rest = np.vstack((others[0], left)), np.vstack((others[1], right))
        for start, end, kind in seeds:
            if (end - start <= EPS).any():
                continue
            if (np.minimum(end, right) - np.maximum(start, left) > EPS).all():
                continue
            c, d = _expand(start, end, *rest, lo, hi, first)
            other = _fit(problem, x, r, d - c, u)
            if other is not None and _place(q, out, r, other, c, d, lo, hi):
                return out, kind
    return None, None
