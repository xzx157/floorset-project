"""Improve HPWL by sliding contact-connected components along one axis."""

import numpy as np
from numba import njit

from ..v020_refined_reference.geometry import valid_layout
from ..v020_refined_reference.neighborhood import boundary_satisfied
from ..v020_refined_reference.polish import contact_tree, primitives


@njit(inline="always")
def _root(parents, i):
    while parents[i] != i:
        parents[i] = parents[parents[i]]
        i = parents[i]
    return i


@njit(cache=False)
def _slide(r, fixed, contacts, contact_axes, axis, first, second, weights, modules, pins, pin_weights):
    n = len(r)
    tangent = 1 - axis
    minimum = r[:, axis].min()
    maximum = (r[:, axis] + r[:, axis + 2]).max()
    transverse = r[:, tangent].copy()
    transverse_end = transverse + r[:, tangent + 2]
    parents = np.arange(n)
    for edge, normal in zip(contacts, contact_axes):
        if normal == axis:
            parents[_root(parents, edge[0])] = _root(parents, edge[1])
    component = np.asarray([_root(parents, i) for i in range(n)])
    locked = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        if fixed[i]:
            locked[component[i]] = True
    candidates = np.empty(len(first) + len(modules))
    coefficients = np.empty(len(candidates))
    grid = 2. ** -24

    for root in range(n):
        if locked[root] or parents[root] != root:
            continue
        lo, hi = -np.inf, np.inf
        for i in range(n):
            if component[i] != root:
                continue
            start, end = r[i, axis], r[i, axis] + r[i, axis + 2]
            lo, hi = max(lo, minimum - start), min(hi, maximum - end)
            for j in range(n):
                if (component[j] == root or transverse_end[i] <= transverse[j]
                        or transverse_end[j] <= transverse[i]):
                    continue
                if start <= r[j, axis]:
                    hi = min(hi, max(0., r[j, axis] - end))
                else:
                    lo = max(lo, min(0., r[j, axis] + r[j, axis + 2] - start))
        for edge, normal in zip(contacts, contact_axes):
            i, j = edge
            if normal == axis or (component[i] == root) == (component[j] == root):
                continue
            if component[i] != root:
                i, j = j, i
            left, right = r[i, axis], r[i, axis] + r[i, axis + 2]
            other_left, other_right = r[j, axis], r[j, axis] + r[j, axis + 2]
            margin = min(.5 * (min(right, other_right) - max(left, other_left)), 1e-5)
            lo = max(lo, other_left + margin - right)
            hi = min(hi, other_right - margin - left)
        lo, hi = np.ceil(lo / grid) * grid, np.floor(hi / grid) * grid
        if lo >= hi:
            continue

        k, total = 0, 0.
        for i, j, weight in zip(first, second, weights):
            if (component[i] == root) == (component[j] == root):
                continue
            if component[i] != root:
                i, j = j, i
            candidates[k] = r[j, axis] + .5 * r[j, axis + 2] - r[i, axis] - .5 * r[i, axis + 2]
            coefficients[k] = weight
            total += weight
            k += 1
        for i, pin, weight in zip(modules, pins, pin_weights):
            if component[i] == root:
                candidates[k] = pin - r[i, axis] - .5 * r[i, axis + 2]
                coefficients[k] = weight
                total += weight
                k += 1
        if k == 0:
            continue
        cumulative = 0.
        for idx in np.argsort(candidates[:k]):
            cumulative += coefficients[idx]
            if cumulative >= .5 * total:
                delta = min(max(np.round(candidates[idx] / grid) * grid, lo), hi)
                for i in range(n):
                    if component[i] == root:
                        r[i, axis] += delta
                break


def sweep(problem, layout, quality):
    best = np.ascontiguousarray(layout, dtype=np.float64).copy()
    flags = problem.constraints
    tree, joined = contact_tree(best, quality)
    tree = np.ascontiguousarray(tree[np.asarray(joined, dtype=bool)], dtype=np.int64)
    a, b = best[tree[:, 0]], best[tree[:, 1]]
    normal_gaps = np.minimum(abs(a[:, :2] + a[:, 2:] - b[:, :2]),
                             abs(b[:, :2] + b[:, 2:] - a[:, :2]))
    axes = normal_gaps.argmin(axis=1).astype(np.int64, copy=False)
    satisfied = boundary_satisfied(best, flags)
    weights = np.ascontiguousarray(quality.weights)
    pin_weights = np.ascontiguousarray(quality.pin_weights)
    first = np.ascontiguousarray(quality.first, dtype=np.int64)
    second = np.ascontiguousarray(quality.second, dtype=np.int64)
    modules = np.ascontiguousarray(quality.pin_modules, dtype=np.int64)
    for axis in (0, 1, 0, 1):
        fixed = (flags[:, 1] > 0) | (satisfied & ((flags[:, 4] & (3 if axis == 0 else 12)) != 0))
        _slide(best, fixed, tree, axes, axis, first, second, weights,
               modules, np.ascontiguousarray(quality.pin_coordinates[:, axis]), pin_weights)
    if valid_layout(best, problem.area_targets, flags, problem.target_positions):
        old, new = primitives(layout, quality), primitives(best, quality)
        if new[0] <= old[0] + 1e-10 and new[1] <= old[1] + 1e-8 and new[2] <= old[2]:
            return best
    return layout


def warmup():
    r = np.asarray([[0., 0., 1., 1.], [2., 0., 1., 1.]])
    edges = np.asarray([0], dtype=np.int64)
    _slide(r, np.zeros(2, dtype=np.bool_), np.empty((0, 2), dtype=np.int64), edges[:0],
           0, edges, edges + 1, np.ones(1), edges, np.zeros(1), np.ones(1))
