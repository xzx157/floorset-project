"""The v020 fixed-shape QP with a cooperative wall-clock deadline."""

import time

import clarabel
import numpy as np
from scipy import sparse

from ..v020_refined_reference.geometry import valid_layout
from ..v020_refined_reference.kernels import separation_pairs
from ..v020_refined_reference.legalize import snap_tree
from ..v020_refined_reference.polish import contact_tree, primitives, quality_bound
from .kernels import reduce_pairs, scatter_add


def _position_program(problem, layout, quality, penalty, scale, wire_reference):
    n, flags, known = problem.block_count, problem.constraints, problem.target_positions
    r = layout / scale
    tree, hard = contact_tree(layout, quality)
    low = r[:, :2].min(axis=0)
    high = (r[:, :2] + r[:, 2:]).max(axis=0)
    left, right, bottom, top = range(2 * n, 2 * n + 4)
    boundary = np.flatnonzero(flags[:, 4] > 0)
    slack = {int(block): 2 * n + 4 + k for k, block in enumerate(boundary)}
    disconnected = np.flatnonzero(~np.asarray(hard, dtype=bool))
    soft = {int(edge): 2 * n + 4 + len(boundary) + k for k, edge in enumerate(disconnected)}
    size = 2 * n + 4 + len(boundary) + len(soft)
    matrix = np.eye(size) * 1e-5
    initial = np.zeros(size)
    initial[:2 * n] = r[:, :2].T.reshape(-1)
    initial[[left, right, bottom, top]] = [low[0], high[0], low[1], high[1]]
    linear = -1e-5 * initial
    width, height = high - low
    linear[[left, right, bottom, top]] += np.asarray([-.5 * height, .5 * height, -.5 * width, .5 * width])
    rows, columns, values, lower, upper = [], [], [], [], []

    def row(terms, lo, hi):
        for column, value in terms.items():
            rows.append(len(lower))
            columns.append(int(column))
            values.append(float(value))
        lower.append(lo)
        upper.append(hi)

    row({left: 1.}, 0., np.inf)
    row({bottom: 1.}, 0., np.inf)
    for block in range(n):
        for axis, lo, hi in ((0, left, right), (1, bottom, top)):
            idx = block + axis * n
            row({idx: 1., lo: -1.}, 0., np.inf)
            row({idx: 1., hi: -1.}, -np.inf, -r[block, axis + 2])
            if flags[block, 1] > 0:
                position = known[block, axis] / scale
                row({idx: 1.}, position, position)
            else:
                position = r[block, axis]
                row({idx: 1.}, max(0., position - .04), position + .04)
        if block in slack:
            index = slack[block]
            linear[index] += penalty
            walls = (
                (1, {block: 1., left: -1.}, 0.),
                (2, {block: 1., right: -1.}, -r[block, 2]),
                (4, {block + n: 1., top: -1.}, -r[block, 3]),
                (8, {block + n: 1., bottom: -1.}, 0.),
            )
            for bit, terms, target in walls:
                if int(flags[block, 4]) & bit:
                    row(terms | {index: -1.}, -np.inf, target)
                    row({col: -value for col, value in terms.items()} | {index: -1.}, -np.inf, -target)

    first, second, choices = separation_pairs(r, flags, np.zeros((n, n, 4)), True, False, False)
    required = reduce_pairs(n, first, second, choices)
    if required is None:
        return None, tree
    for a, b, direction in zip(first[required], second[required], choices[required]):
        a, b = (a, b) if direction in (0, 2) else (b, a)
        axis = int(direction >= 2)
        row({int(a + axis * n): 1., int(b + axis * n): -1.}, -np.inf, -r[a, axis + 2])

    for edge, ((i, j), touching) in enumerate(zip(tree, hard)):
        gaps = np.asarray([r[j, 0] - r[i, 0] - r[i, 2], r[i, 0] - r[j, 0] - r[j, 2],
                           r[j, 1] - r[i, 1] - r[i, 3], r[i, 1] - r[j, 1] - r[j, 3]])
        direction = int(abs(gaps).argmin()) if touching else int(gaps.argmax())
        a, b = (i, j) if direction in (0, 2) else (j, i)
        axis = int(direction >= 2)
        tangent = 1 - axis
        terms = {int(a + axis * n): 1., int(b + axis * n): -1.}
        if touching:
            row(terms, -r[a, axis + 2], -r[a, axis + 2])
        else:
            for column, value in terms.items():
                linear[column] -= penalty * value
        overlap = min(r[i, tangent] + r[i, tangent + 2], r[j, tangent] + r[j, tangent + 2])
        overlap -= max(r[i, tangent], r[j, tangent])
        extent = min(r[i, tangent + 2], r[j, tangent + 2])
        margin = min(max(overlap, 0.) / 2, .01 * extent) if touching else .001 * extent
        if not touching:
            linear[soft[edge]] += penalty
        for a, b in ((i, j), (j, i)):
            terms = {int(b + tangent * n): 1., int(a + tangent * n): -1.}
            if not touching:
                terms[soft[edge]] = -1.
            row(terms, -np.inf, r[a, tangent + 2] - margin)
        if not touching:
            row({soft[edge]: 1.}, 0., np.inf)

    coefficient = .5 * scale / wire_reference
    centers = r[:, :2] + r[:, 2:] / 2
    for axis in (0, 1):
        i, j = quality.first, quality.second
        a, b = i + axis * n, j + axis * n
        weight = coefficient * quality.weights / np.maximum(abs(centers[i, axis] - centers[j, axis]), .005)
        for x, y, value in ((a, a, weight), (b, b, weight), (a, b, -weight), (b, a, -weight)):
            scatter_add(matrix, (x, y), value)
        constant = (r[i, axis + 2] - r[j, axis + 2]) / 2
        scatter_add(linear, a, weight * constant)
        scatter_add(linear, b, -weight * constant)
        i = quality.pin_modules
        constant = r[i, axis + 2] / 2 - quality.pin_coordinates[:, axis] / scale
        weight = coefficient * quality.pin_weights / np.maximum(abs(r[i, axis] + constant), .005)
        scatter_add(matrix, (i + axis * n, i + axis * n), weight)
        scatter_add(linear, i + axis * n, weight * constant)

    constraints = sparse.csc_matrix((values, (rows, columns)), shape=(len(lower), size))
    lower, upper = np.asarray(lower), np.asarray(upper)
    equal = np.isfinite(lower) & np.isfinite(upper) & (abs(upper - lower) < 1e-14)
    up = np.isfinite(upper) & ~equal
    down = np.isfinite(lower) & ~equal
    blocks, targets, cones = [], [], []
    if equal.any():
        blocks.append(constraints[equal])
        targets.append(upper[equal])
        cones.append(clarabel.ZeroConeT(int(equal.sum())))
    if up.any():
        blocks.append(constraints[up])
        targets.append(upper[up])
        cones.append(clarabel.NonnegativeConeT(int(up.sum())))
    if down.any():
        blocks.append(-constraints[down])
        targets.append(-lower[down])
        cones.append(clarabel.NonnegativeConeT(int(down.sum())))
    program = (sparse.csc_matrix(np.triu(matrix)), linear, sparse.vstack(blocks, format="csc"),
               np.concatenate(targets), cones)
    return program, tree


def polish(problem, layout, quality, deadline):
    """Return the latest accepted legal layout and the number of attempted QPs."""
    n, flags, known = problem.block_count, problem.constraints, problem.target_positions
    best = np.asarray(layout, dtype=np.float64).copy()
    scale = np.sqrt(problem.area_targets.sum())
    wire_reference = max(1e-6, .29732468724250793 * (quality.weights.sum() + quality.pin_weights.sum()) * scale)
    mode = 0
    calls = 0
    for _ in range(4):
        if time.perf_counter() >= deadline:
            break
        program, tree = _position_program(problem, best, quality, (2., .2, 0.)[mode], scale, wire_reference)
        remaining = deadline - time.perf_counter()
        if program is None or remaining <= 0.:
            break
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = 80
        settings.tol_feas = settings.tol_gap_abs = settings.tol_gap_rel = 1e-10
        settings.time_limit = min(.5, remaining)
        solver = clarabel.DefaultSolver(*program, settings)
        if time.perf_counter() >= deadline:
            break
        solution = solver.solve()
        calls += 1
        if time.perf_counter() >= deadline or str(solution.status) not in ("Solved", "AlmostSolved"):
            break
        if solution.x is None or not np.isfinite(solution.x).all():
            break
        candidate = best.copy()
        grid = 2. ** -24
        candidate[:, :2] = np.maximum(0., np.round(np.asarray(solution.x[:2 * n]).reshape(2, n).T * scale / grid) * grid)
        candidate[flags[:, 1] > 0] = known[flags[:, 1] > 0]
        before = primitives(best, quality)
        winner, winning = None, 1.
        for option in (candidate, snap_tree(candidate, flags, tree)):
            if not valid_layout(option, problem.area_targets, flags, known):
                continue
            after = primitives(option, quality)
            value = quality_bound(before, after, quality.maximum)
            improves = after[0] < before[0] - 1e-10 or after[1] < before[1] - 1e-8 or after[2] < before[2]
            if value <= winning and (value < 1. - 1e-9 or improves):
                winner, winning = option, value
        if time.perf_counter() >= deadline:
            break
        if winner is not None:
            best = winner
        else:
            mode += 1
            if mode == 3:
                break
    return best, calls
