"""Active-set projection using shared log ratios to preserve area exactly."""

import numpy as np
import osqp
from scipy import sparse


def boundary_compatible_scores(scores, first_code, second_code):
    scores = scores.copy()
    forbidden = [first_code & 2 or second_code & 1, first_code & 1 or second_code & 2,
                 first_code & 4 or second_code & 8, first_code & 8 or second_code & 4]
    scores[np.asarray(forbidden, dtype=bool)] = -np.inf
    return scores


def boundary_separation(scores, first_code, second_code):
    first_roles = (int(bool(first_code & 2))-int(bool(first_code & 1)),
                   int(bool(first_code & 4))-int(bool(first_code & 8)))
    second_roles = (int(bool(second_code & 2))-int(bool(second_code & 1)),
                    int(bool(second_code & 4))-int(bool(second_code & 8)))
    choices = []
    for axis in (0, 1):
        if first_roles[axis] != second_roles[axis]:
            choices.append(2*axis + int(first_roles[axis] > second_roles[axis]))
    compatible = boundary_compatible_scores(scores, first_code, second_code)
    if choices:
        return max(choices, key=lambda choice: compatible[choice])
    return int(compatible.argmax()) if np.isfinite(compatible).any() else None


def flexible_projection(rectangles, flags, directions, tree, contact_hard=True, boundary_hard=True, rounds=24, seed=None):
    n = len(rectangles)
    initial = rectangles.copy()
    current = rectangles.copy() if seed is None else seed.copy()
    rigid = (flags[:, :2] > 0).any(-1)
    anchored = flags[:, 1] > 0
    frozen = rigid.copy()
    representative = np.arange(n)
    for group in np.unique(flags[:, 2]):
        if group <= 0:
            continue
        members = np.flatnonzero(flags[:, 2] == group)
        if np.allclose(initial[members, 2:], initial[members[0], 2:], atol=1e-8, rtol=0):
            representative[members] = members[0]
            if rigid[members].any():
                frozen[members] = True
    unique = sorted(set(representative[~frozen]))
    lookup = {member: index for index, member in enumerate(unique)}
    shape_index = np.array([-1 if frozen[i] else lookup[representative[i]] for i in range(n)])
    shape_count = len(unique)
    size = 2*n + shape_count + 4
    left, right, bottom, top = range(size-4, size)
    centers = initial[:, :2] + initial[:, 2:] / 2
    cumulative = np.zeros(shape_count)
    active = set(tree) if contact_hard else set()
    best = None
    for iteration in range(rounds):
        overlap = np.minimum(current[:, None, :2]+current[:, None, 2:], current[None, :, :2]+current[None, :, 2:]) - np.maximum(current[:, None, :2], current[None, :, :2])
        if iteration > 0 or not boundary_hard:
            active.update(zip(*np.where(np.triu((overlap > -1e-7).all(-1), 1))))
        matrix = np.eye(size)*1e-7
        linear = np.zeros(size)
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

        def shape_term(coefficients, module, axis, multiplier):
            shape = shape_index[module]
            if shape >= 0:
                column = 2*n+shape
                derivative = current[module, 2+axis] * (0.5 if axis == 0 else -0.5)
                coefficients[column] = coefficients.get(column, 0) + multiplier*derivative
            return coefficients

        low = current[:, :2].min(0)
        high = (current[:, :2]+current[:, 2:]).max(0)
        frame = high-low
        area_weight = 0.5 / max(initial[:, 2:].prod(-1).sum(), 1e-8)
        linear[[left, right]] += np.array([-1, 1])*frame[1]*area_weight
        linear[[bottom, top]] += np.array([-1, 1])*frame[0]*area_weight
        for shape, member in enumerate(unique):
            preference({2*n+shape: 1}, -cumulative[shape], 0.003)
            preference({2*n+shape: 1}, 0, 0.006)
            limit = 2.0 if iteration < 3 else 0.5
            if iteration >= rounds-4:
                limit = 0
            base = np.log(initial[member, 2]/initial[member, 3])
            lower_step = max(-limit, -8-base-cumulative[shape])
            upper_step = min(limit, 8-base-cumulative[shape])
            if limit == 0:
                lower_step = upper_step = 0
            constrain({2*n+shape: 1}, lower_step, upper_step)
        for i in range(n):
            x, y = i, n+i
            width, height = current[i, 2:]
            preference(shape_term({x: 1}, i, 0, 0.5), centers[i, 0]-current[i, 0]-width/2, 1)
            preference(shape_term({y: 1}, i, 1, 0.5), centers[i, 1]-current[i, 1]-height/2, 1)
            if anchored[i]:
                constrain({x: 1}, initial[i, 0]-current[i, 0], initial[i, 0]-current[i, 0])
                constrain({y: 1}, initial[i, 1]-current[i, 1], initial[i, 1]-current[i, 1])
            constrain({x: 1, left: -1}, low[0]-current[i, 0], np.inf)
            constrain(shape_term({right: 1, x: -1}, i, 0, -1), current[i, 0]+width-high[0], np.inf)
            constrain({y: 1, bottom: -1}, low[1]-current[i, 1], np.inf)
            constrain(shape_term({top: 1, y: -1}, i, 1, -1), current[i, 1]+height-high[1], np.inf)
            boundaries = (
                (1, {x: 1, left: -1}, low[0]-current[i, 0]),
                (2, shape_term({x: 1, right: -1}, i, 0, 1), high[0]-current[i, 0]-width),
                (4, shape_term({y: 1, top: -1}, i, 1, 1), high[1]-current[i, 1]-height),
                (8, {y: 1, bottom: -1}, low[1]-current[i, 1]))
            for bit, coefficients, target in boundaries:
                if int(flags[i, 4]) & bit:
                    if boundary_hard:
                        constrain(coefficients, target, target)
                    else:
                        preference(coefficients, target, 8)
        for i, j in sorted(active | tree):
            if anchored[i] and anchored[j]:
                continue
            a, b = current[i], current[j]
            gaps = np.array([b[0]-a[0]-a[2], a[0]-b[0]-b[2], b[1]-a[1]-a[3], a[1]-b[1]-b[3]])
            logits = directions[i, j]
            seed_rectangles = initial if seed is None else seed
            a0, b0 = seed_rectangles[i], seed_rectangles[j]
            seed_gaps = np.array([b0[0]-a0[0]-a0[2], a0[0]-b0[0]-b0[2],
                                  b0[1]-a0[1]-a0[3], a0[1]-b0[1]-b0[3]])
            scores = seed_gaps if boundary_hard else seed_gaps + 0.02*(logits-logits.max())
            if boundary_hard:
                choice = boundary_separation(scores, int(flags[i, 4]), int(flags[j, 4]))
            else:
                choice = int(scores.argmax())
            if choice is None:
                return best
            first, second = (i, j) if choice in (0, 2) else (j, i)
            axis = 0 if choice < 2 else 1
            offset = axis*n
            coefficients = shape_term({second+offset: 1, first+offset: -1}, first, axis, -1)
            target = current[first, axis]+current[first, 2+axis]-current[second, axis]
            if (i, j) in active:
                constrain(coefficients, target, np.inf)
            if (i, j) in tree:
                if contact_hard:
                    constrain(coefficients, target, target)
                    tangent = 1-axis
                    tangent_offset = tangent*n
                    minimum = min(current[first, 2+tangent], current[second, 2+tangent])*0.02
                    for a, b in ((first, second), (second, first)):
                        tangent_coefficients = shape_term({a+tangent_offset: 1, b+tangent_offset: -1}, a, tangent, 1)
                        tangent_target = minimum-current[a, tangent]-current[a, 2+tangent]+current[b, tangent]
                        constrain(tangent_coefficients, tangent_target, np.inf)
                else:
                    preference(coefficients, target, 4)
        a = sparse.csc_matrix((values, (rows, columns)), shape=(len(lower), size))
        solver = osqp.OSQP()
        solver.setup(P=sparse.csc_matrix(np.triu(matrix)), q=linear, A=a, l=np.array(lower), u=np.array(upper),
                     verbose=False, eps_abs=1e-9, eps_rel=1e-9, max_iter=8000, polishing=True, time_limit=1.5)
        solved = solver.solve()
        if solved.x is None or solved.info.status_val not in (1, 2):
            return best
        delta = solved.x
        current[:, 0] += delta[:n]
        current[:, 1] += delta[n:2*n]
        shape_delta = delta[2*n:2*n+shape_count]
        cumulative += shape_delta
        for i in range(n):
            if shape_index[i] >= 0:
                change = cumulative[shape_index[i]]/2
                current[i, 2] = initial[i, 2]*np.exp(change)
                current[i, 3] = initial[i, 3]*np.exp(-change)
        current[rigid, 2:] = initial[rigid, 2:]
        current[anchored] = initial[anchored]
        overlap = np.minimum(current[:, None, :2]+current[:, None, 2:], current[None, :, :2]+current[None, :, 2:]) - np.maximum(current[:, None, :2], current[None, :, :2])
        clear = not np.triu((overlap > 1e-9).all(-1), 1).any()
        if clear:
            best = current.copy()
            if iteration >= 3 and np.max(np.abs(shape_delta), initial=0) < 1e-4:
                return best
    return best

