"""One sparse joint projection, derived from v157 and v048's area bounds."""

import math

import numpy as np
from scipy import sparse

from ..v020_refined_reference.kernels import greedy, separation_pairs
from ..v052_compiled_geometry.kernels import reduce_pairs


def wire_model(center, quality):
    """Gradient and diagonal curvature in *center displacement* coordinates."""
    n = len(center)
    gradient = np.zeros_like(center)
    curvature = np.zeros_like(center)
    first, second = quality.first, quality.second
    modules = quality.pin_modules
    scale = .5 / max(quality.wire_reference, 1e-8)
    for axis in (0, 1):
        x = center[:, axis]
        delta = x[first] - x[second]
        coeff = scale * quality.weights / np.maximum(abs(delta), .005)
        pin_delta = x[modules] - quality.pin_coordinates[:, axis]
        pin_coeff = scale * quality.pin_weights / np.maximum(abs(pin_delta), .005)

        def accumulate(index, values):
            return np.bincount(index, weights=values, minlength=n)

        gradient[:, axis] = (accumulate(first, coeff * delta)
                             - accumulate(second, coeff * delta)
                             + accumulate(modules, pin_coeff * pin_delta))
        # (di - dj)^2 <= 2 di^2 + 2 dj^2. Pins have zero displacement.
        curvature[:, axis] = (2 * (accumulate(first, coeff) + accumulate(second, coeff))
                              + accumulate(modules, pin_coeff))
    return gradient, curvature


def area_rows(rows, current, areas, groups):
    """One SOC lower bound and one affine upper bound per shared shape."""
    for g, members in enumerate(groups):
        w = 2 * (len(current) + g)
        h = w + 1
        lower = .99004 * float(areas[members].max())
        upper = 1.00996 * float(areas[members].min())
        if lower > upper:
            return False
        rows.second_order.append([({w: -1., h: -1.}, 0.), ({w: -1., h: 1.}, 0.),
                                  ({}, 2 * math.sqrt(lower))])
        width, height = current[members[0], 2:]
        ratio = math.sqrt(width / height)
        rows.add({w: 1. / ratio, h: ratio}, 2 * math.sqrt(upper))
    return True


def project(current, areas, flags, known, shape_index, groups, tree, directions,
            quality, contact_hard, boundary_hard, backend, row_type, recovery=False):
    n = len(current)
    size = 2 * (n + len(groups)) + 2
    witness = greedy(current, flags) if recovery else current
    pairs = separation_pairs(witness, flags, directions, True, boundary_hard, False)
    if pairs is None:
        return []
    i, j, choices = pairs
    required = reduce_pairs(n, i, j, choices)
    if required is None:
        return []
    contacts = np.zeros((n, n), dtype=bool)
    if len(tree):
        endpoints = tree.astype(np.int64)
        contacts[endpoints[:, 0], endpoints[:, 1]] = True
    joined = contacts[i, j]
    if contact_hard and np.any(joined & ~required):
        return []

    rows = row_type()
    if not area_rows(rows, current, areas, groups):
        return []
    matrix = np.eye(size) * 1e-6
    linear = np.zeros(size)
    high = (current[:, :2] + current[:, 2:]).max(0)
    linear[-2:] = .5 * np.maximum(high[::-1], .1) / quality.area
    center = current[:, :2] + .5 * current[:, 2:]
    gradient, curvature = wire_model(center, quality)

    def dimension(terms, block, axis, coefficient=1.):
        group = shape_index[block]
        if group < 0:
            return coefficient * current[block, 2 + axis]
        terms[2 * (n + group) + axis] = coefficient
        return 0.

    def quadratic(terms, target, weight, slope=0.):
        # weight/2 * (a'x - target)^2 + slope * (a'x - target).
        for u, a in terms.items():
            linear[u] += a * (slope - weight * target)
            for v, b in terms.items():
                matrix[u, v] += weight * a * b

    for block in range(n):
        code = int(flags[block, 4])
        for axis, low, high_bit in ((0, 1, 2), (1, 8, 4)):
            p = block + axis * n
            if flags[block, 1] > 0:
                rows.add({p: 1.}, known[block, axis], equality=True)
            rows.add({p: -1.}, 0., equality=bool(boundary_hard and code & low))
            upper = {p: 1., size - 2 + axis: -1.}
            rhs = -dimension(upper, block, axis)
            rows.add(upper, rhs, equality=bool(boundary_hard and code & high_bit))
            if not boundary_hard:
                if code & low:
                    quadratic({p: 1.}, 0., 24.)
                if code & high_bit:
                    quadratic(upper, rhs, 24.)
            terms = {p: 1.}
            target = center[block, axis] - dimension(terms, block, axis, .5)
            quadratic(terms, target, curvature[block, axis] + .0002, gradient[block, axis])

    for k in np.flatnonzero(required | joined):
        a, b = (i[k], j[k]) if choices[k] % 2 == 0 else (j[k], i[k])
        axis = int(choices[k] >= 2)
        terms = {a + axis * n: 1., b + axis * n: -1.}
        rhs = -dimension(terms, a, axis)
        if required[k]:
            rows.add(terms, rhs, equality=bool(contact_hard and joined[k]))
        if not joined[k]:
            continue
        if not contact_hard:
            quadratic(terms, rhs, 16.)
            continue
        tangent = 1 - axis
        margin = .002 * min(current[a, 2 + tangent], current[b, 2 + tangent])
        for u, v in ((a, b), (b, a)):
            terms = {v + tangent * n: 1., u + tangent * n: -1.}
            offset = dimension(terms, u, tangent, -1.)
            rows.add(terms, -margin - offset)

    settings = backend.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 60
    solver = backend.DefaultSolver(sparse.csc_matrix(np.triu(matrix)), linear,
                                   *rows.matrix(size), settings)
    solution = solver.solve()
    if str(solution.status) not in ("Solved", "AlmostSolved"):
        if not recovery and not contact_hard and not boundary_hard:
            return project(current, areas, flags, known, shape_index, groups, tree,
                           directions, quality, False, False, backend, row_type, True)
        return []
    x = np.asarray(solution.x)
    result = current.copy()
    result[:, :2] = x[:2*n].reshape(2, n).T
    for g, members in enumerate(groups):
        start = 2 * (n + g)
        result[members, 2:] = x[start:start + 2]
    result[flags[:, 1] > 0] = known[flags[:, 1] > 0]
    return [result]
