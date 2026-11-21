"""Sparse minimum-displacement projection with checked deterministic recovery."""

import math
import time

import numpy as np
import osqp
from scipy import sparse
from .kernels import LayoutQuality, greedy, separation_pairs
from .compact import compact

from .flexible import flexible_projection
from .contact_repair import repair_group_contacts


def collisions(rectangles, tolerance=1e-6):
    r = np.asarray(rectangles, dtype=np.float64)
    if not len(r):
        return False
    overlap = np.minimum(r[:, None, :2] + r[:, None, 2:], r[None, :, :2] + r[None, :, 2:]) - np.maximum(r[:, None, :2], r[None, :, :2])
    return bool(np.triu((overlap > tolerance).all(-1), 1).any())


def valid_layout(rectangles, areas, flags, known):
    r = np.asarray(rectangles)
    if r.shape != (len(areas), 4) or not np.isfinite(r).all() or (r[:, 2:] <= 0).any() or collisions(r):
        return False
    rigid = (flags[:, :2] > 0).any(-1)
    free = ~rigid
    if (np.abs(r[free, 2:].prod(-1) / areas[free] - 1) > 0.01).any():
        return False
    if not np.allclose(r[rigid, 2:], known[rigid, 2:], atol=1e-7, rtol=0):
        return False
    anchored = flags[:, 1] > 0
    return np.allclose(r[anchored], known[anchored], atol=1e-7, rtol=0)


def contact_tree(rectangles, flags, scores):
    result = []
    centers = rectangles[:, :2] + rectangles[:, 2:] / 2
    for group in np.unique(flags[:, 3]):
        if group <= 0:
            continue
        members = np.flatnonzero(flags[:, 3] == group).tolist()
        reached = {members[0]}
        while len(reached) < len(members):
            _, i, j = max((scores[i, j] - 2 * np.linalg.norm(centers[i]-centers[j]), i, j)
                          for i in reached for j in members if j not in reached)
            result.append((min(i, j), max(i, j)))
            reached.add(j)
    return set(result)


def project(rectangles, flags, directions, contacts, strict, alternative=False, boundary_strict=None, role_topology=False, preferred_positions=None):
    boundary_strict = strict if boundary_strict is None else boundary_strict
    n = len(rectangles)
    size = 2*n + 4
    preferred = rectangles[:, :2] if preferred_positions is None else preferred_positions
    original = preferred.T.reshape(-1)
    widths, heights = rectangles[:, 2], rectangles[:, 3]
    matrix = np.eye(size) * 1e-7
    matrix[:2*n, :2*n] += 2 * np.eye(2*n)
    linear = np.zeros(size)
    linear[:2*n] = -2 * original
    left, right, bottom, top = range(2*n, size)
    linear[[left, bottom]] = -0.001
    linear[[right, top]] = 0.001
    rows, columns, values, lower, upper = [], [], [], [], []

    def constrain(coefficients, lo, hi):
        row = len(lower)
        for column, value in coefficients.items():
            rows.append(row)
            columns.append(column)
            values.append(value)
        lower.append(lo)
        upper.append(hi)

    def preference(coefficients, target, weight):
        indices = list(coefficients)
        vector = np.array(list(coefficients.values()))
        matrix[np.ix_(indices, indices)] += 2*weight*np.outer(vector, vector)
        linear[indices] -= 2*weight*target*vector

    tree = contact_tree(rectangles, flags, contacts)
    for i in range(n):
        if flags[i, 1] > 0:
            constrain({i: 1}, rectangles[i, 0], rectangles[i, 0])
            constrain({n+i: 1}, rectangles[i, 1], rectangles[i, 1])
        constrain({i: 1, left: -1}, 0, np.inf)
        constrain({right: 1, i: -1}, widths[i], np.inf)
        constrain({n+i: 1, bottom: -1}, 0, np.inf)
        constrain({top: 1, n+i: -1}, heights[i], np.inf)
        boundary = int(flags[i, 4])
        for bit, coefficients, target in (
            (1, {i: 1, left: -1}, 0), (2, {right: 1, i: -1}, widths[i]),
            (4, {top: 1, n+i: -1}, heights[i]), (8, {n+i: 1, bottom: -1}, 0)):
            if boundary & bit:
                if boundary_strict:
                    constrain(coefficients, target, target)
                else:
                    preference(coefficients, target, 8)
    pairs = separation_pairs(rectangles, flags, directions, alternative, boundary_strict, role_topology)
    if pairs is None:
        return None
    first, second, choices = pairs
    forward = np.isin(choices, [0, 2])
    aa, bb = np.where(forward, first, second), np.where(forward, second, first)
    axes = (choices >= 2).astype(int)
    offsets = axes*n
    extent = rectangles[aa, 2+axes]
    base = len(lower)
    rows.extend(np.repeat(np.arange(base, base+len(aa)), 2).tolist())
    columns.extend(np.column_stack((bb+offsets, aa+offsets)).reshape(-1).tolist())
    values.extend(np.tile([1., -1.], len(aa)).tolist())
    lower.extend(extent.tolist())
    upper.extend([np.inf]*len(aa))
    is_contact = np.isin(first*n+second, [i*n+j for i, j in tree])
    for a, b, axis, length in zip(aa[is_contact], bb[is_contact], axes[is_contact], extent[is_contact]):
        offset = axis*n
        coefficients = {b+offset: 1, a+offset: -1}
        if strict:
            constrain(coefficients, length, length)
            tangent = (1-axis)*n
            lengths = rectangles[:, 3-axis]
            minimum = min(lengths[a], lengths[b])*0.05
            constrain({a+tangent: 1, b+tangent: -1}, minimum-lengths[a], lengths[b]-minimum)
        else:
            preference(coefficients, length, 4)
    constraint_matrix = sparse.csc_matrix((values, (rows, columns)), shape=(len(lower), size))
    solver = osqp.OSQP()
    solver.setup(P=sparse.csc_matrix(np.triu(matrix)), q=linear, A=constraint_matrix,
                 l=np.array(lower), u=np.array(upper), verbose=False, eps_abs=1e-9, eps_rel=1e-9,
                 max_iter=6000, polishing=True, time_limit=2.0)
    solver.warm_start(x=np.concatenate((rectangles[:, :2].T.reshape(-1), [rectangles[:, 0].min(), (rectangles[:, 0]+widths).max(),
                                                 rectangles[:, 1].min(), (rectangles[:, 1]+heights).max()])))
    solution = solver.solve()
    if solution.x is None or solution.info.status_val not in (1, 2):
        return None
    result = rectangles.copy()
    result[:, :2] = solution.x[:2*n].reshape(2, n).T
    result[flags[:, 1] > 0] = rectangles[flags[:, 1] > 0]
    return snap_contacts(result, flags, tree) if strict else result


def snap_contacts(rectangles, flags, tree):
    """Make solver contact equalities exact in emitted floating-point rectangles."""
    result = rectangles.copy()
    adjacent = {i: [] for i in range(len(result))}
    for i, j in tree:
        adjacent[i].append(j)
        adjacent[j].append(i)
    visited = set()
    order = sorted(range(len(result)), key=lambda i: (-int(flags[i, 1] > 0), i))
    for root in order:
        if root in visited:
            continue
        visited.add(root)
        queue = [root]
        for parent in queue:
            for child in adjacent[parent]:
                if child in visited:
                    continue
                visited.add(child)
                queue.append(child)
                if flags[child, 1] > 0:
                    continue
                a, b = result[parent], result[child]
                residuals = [abs(a[0]+a[2]-b[0]), abs(b[0]+b[2]-a[0]),
                             abs(a[1]+a[3]-b[1]), abs(b[1]+b[3]-a[1])]
                direction = int(np.argmin(residuals))
                if residuals[direction] > 1e-5:
                    continue
                if direction == 0:
                    b[0] = a[0]+a[2]
                elif direction == 1:
                    b[0] = a[0]-b[2]
                elif direction == 2:
                    b[1] = a[1]+a[3]
                else:
                    b[1] = a[1]-b[3]
    return result


def emitted_geometry(rectangles, flags, known):
    result = rectangles.copy()
    rigid = (flags[:, :2] > 0).any(-1)
    anchored = flags[:, 1] > 0
    quantum = 2.0**-24
    result[~rigid, 2:] = np.round(result[~rigid, 2:]/quantum)*quantum
    result[~anchored, :2] = np.round(result[~anchored, :2]/quantum)*quantum
    result[rigid, 2:] = known[rigid, 2:]
    result[anchored] = known[anchored]
    for group in np.unique(flags[:, 2]):
        if group <= 0:
            continue
        members = np.flatnonzero(flags[:, 2] == group)
        if np.max(np.ptp(result[members, 2:], axis=0)) > 1e-5:
            continue
        fixed = members[rigid[members]]
        shape = result[fixed[0], 2:] if len(fixed) else result[members, 2:].mean(0)
        if not len(fixed):
            shape = np.round(shape/quantum)*quantum
        result[members[~rigid[members]], 2:] = shape
    return result


def legalize(rectangles, areas, flags, known, directions, contacts, b2b, p2b, pins):
    start = time.perf_counter()
    rectangles = np.array(rectangles, dtype=np.float64)
    areas, flags, known = [np.asarray(value, dtype=np.float64) for value in (areas, flags, known)]
    rigid = (flags[:, :2] > 0).any(-1)
    anchored = flags[:, 1] > 0
    rectangles[rigid, 2:] = known[rigid, 2:]
    rectangles[anchored] = known[anchored]
    for group in np.unique(flags[:, 2]):
        if group <= 0:
            continue
        members = np.flatnonzero(flags[:, 2] == group)
        fixed = members[rigid[members]]
        free = members[~rigid[members]]
        if len(fixed):
            shape = known[fixed[0], 2:]
            compatible = np.allclose(known[fixed, 2:], shape, atol=1e-7, rtol=0)
            if compatible and np.all(np.abs(shape.prod()/areas[free]-1) <= 0.01):
                rectangles[free, 2:] = shape
    scale = math.sqrt(areas.sum())
    normalized = rectangles / scale
    projection_flags = flags.copy()
    if anchored.any():
        anchor_low = known[anchored, :2].min(0)
        anchor_high = (known[anchored, :2]+known[anchored, 2:]).max(0)
        for i in np.flatnonzero(anchored):
            r = known[i]
            distances = (r[0]-anchor_low[0], anchor_high[0]-r[0]-r[2],
                         anchor_high[1]-r[1]-r[3], r[1]-anchor_low[1])
            if any(int(flags[i, 4]) & bit and distance > 1e-6
                   for bit, distance in zip((1, 2, 4, 8), distances)):
                projection_flags[i, 4] = 0
    free_boundary_flags = projection_flags.copy()
    free_boundary_flags[anchored, 4] = 0
    unavoidable_boundary = int(np.sum((flags[:, 4] > 0) & (projection_flags[:, 4] == 0)))
    route = 'predicted'
    b2b, p2b, pins = [np.asarray(value, dtype=np.float64) for value in (b2b, p2b, pins)]
    quality_model = LayoutQuality(areas, flags, b2b, p2b, pins)
    wire_reference = quality_model.wire(rectangles)
    quality_model.wire_reference = wire_reference
    candidates = []
    seed = greedy(normalized, flags)
    seeded_contacts = contacts.copy()
    for i in range(len(seed)):
        for j in range(i+1, len(seed)):
            a, b = seed[i], seed[j]
            overlap = np.minimum(a[:2]+a[2:], b[:2]+b[2:])-np.maximum(a[:2], b[:2])
            if np.min(np.abs(overlap)) < 1e-8 and overlap.max() > 1e-8:
                seeded_contacts[i, j] += 20
                seeded_contacts[j, i] += 20
    tree = contact_tree(seed, flags, seeded_contacts)
    projection_seed = seed
    best_ring_score = float('inf')
    for preferred in (None, normalized[:, :2]):
        ring = project(seed, free_boundary_flags, directions, seeded_contacts, False,
                       alternative=True, boundary_strict=True, role_topology=True, preferred_positions=preferred)
        if ring is None:
            continue
        emitted = emitted_geometry(ring*scale, flags, known)
        if valid_layout(emitted, areas, flags, known):
            score, _ = quality_model.evaluate(emitted)
            name = 'boundary_role_projection' if preferred is None else 'neural_center_projection'
            candidates.append((score, name, emitted))
            if score < best_ring_score:
                projection_seed = ring
                best_ring_score = score
    for contact_hard, boundary_hard in ((True, True), (True, False), (False, True), (False, False)):
        solver_flags = free_boundary_flags if boundary_hard and not contact_hard else projection_flags
        start_layout = projection_seed if boundary_hard else seed
        candidate = flexible_projection(normalized, solver_flags, directions, tree, contact_hard, boundary_hard, seed=start_layout)
        if candidate is None:
            continue
        candidate *= scale
        candidate = emitted_geometry(candidate, flags, known)
        if contact_hard:
            candidate = snap_contacts(candidate, flags, tree)
        if valid_layout(candidate, areas, flags, known):
            score, _ = quality_model.evaluate(candidate)
            candidates.append((score, f'flex_group{int(contact_hard)}_boundary{int(boundary_hard)}', candidate))
    for strict, boundary_strict, alternative in ((True, True, False), (True, False, False),
                                                  (False, True, False), (False, False, True)):
        solver_flags = free_boundary_flags if boundary_strict and not strict else projection_flags
        candidate = project(normalized, solver_flags, directions, contacts, strict, alternative, boundary_strict)
        if candidate is not None:
            candidate *= scale
            candidate = emitted_geometry(candidate, flags, known)
            if strict:
                candidate = snap_contacts(candidate, flags, contact_tree(normalized, flags, contacts))
            if valid_layout(candidate, areas, flags, known):
                name = f'qp_group{int(strict)}_boundary{int(boundary_strict)}'
                score, _ = quality_model.evaluate(candidate)
                candidates.append((score, name, candidate))
    fallback = emitted_geometry(seed * scale, flags, known)
    if valid_layout(fallback, areas, flags, known):
        score, _ = quality_model.evaluate(fallback)
        candidates.append((score, 'scanline_recovery', fallback))
    if not candidates:
        raise ValueError('No hard-feasible layout could be constructed')
    def quality(layout):
        return quality_model(layout)

    repair_counts = {}
    for score, name, layout in sorted(candidates, key=lambda item: item[0])[:2]:
        repaired, repaired_score, count = repair_group_contacts(layout, flags, scale, quality)
        if count and valid_layout(repaired, areas, flags, known):
            repaired_name = name+'_contact_repair'
            candidates.append((repaired_score, repaired_name, repaired))
            repair_counts[repaired_name] = count
    score, route, result = min(candidates, key=lambda item: item[0])
    repairs = repair_counts.get(route, 0)
    result, score, compactions = compact(result, flags, quality_model,
        lambda r: valid_layout(r, areas, flags, known), lambda r: emitted_geometry(r, flags, known))
    if compactions:
        route += '_irls_compact'
    if not valid_layout(result, areas, flags, known):
        raise ValueError('No hard-feasible layout could be constructed')
    predicted_centers = rectangles[:, :2]+rectangles[:, 2:]/2
    emitted_centers = result[:, :2]+result[:, 2:]/2
    displacement = np.linalg.norm((emitted_centers-predicted_centers)/scale, axis=-1)
    diagnostics = dict(route=route, accepted_compactions=compactions, input_quality_proxy=score, candidates=len(candidates), accepted_contact_repairs=repairs, unavoidable_preplaced_boundary=unavoidable_boundary, mean_normalized_displacement=float(displacement.mean()),
                       maximum_normalized_displacement=float(displacement.max()), seconds=time.perf_counter()-start)
    return [tuple(map(float, row)) for row in result], diagnostics
