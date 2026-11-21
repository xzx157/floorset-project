"""Targeted fixed-shape MILP neighborhoods for remaining soft violations."""

import time
import numpy as np
from scipy import sparse
import highspy
from .kernels import LayoutQuality
from .geometry import valid_layout, emit
from .polish import primitives, quality_bound, contact_tree
from .legalize import snap_tree
from .neighborhood import boundary_satisfied, wire_plane


def propose(r, flags, known, q, target, deadline):
    n = len(r); low = r[:, :2].min(0); high = (r[:, :2]+r[:, 2:]).max(0)
    lower = np.maximum(low, r[:, :2]-.025); upper = np.minimum(high-r[:, 2:], r[:, :2]+.025)
    focus = [target[1]] if target[0] == 'boundary' else [target[1], target[2]]
    for i in focus:
        lower[i] = low; upper[i] = high-r[i, 2:]
    anchored = flags[:, 1] > 0
    lower[anchored] = upper[anchored] = known[anchored, :2]
    lb = lower.T.reshape(-1).tolist()+[0.]; ub = upper.T.reshape(-1).tolist()+[np.inf]
    integrality = [highspy.HighsVarType.kContinuous]*(2*n+1)
    wire = 2*n; rows = []

    def row(terms, lo, hi): rows.append((terms, float(lo), float(hi)))

    def contact(i, j, c):
        a, b = (i, j) if c in (0, 2) else (j, i); axis = int(c >= 2); tangent = 1-axis
        row({int(a+axis*n): 1., int(b+axis*n): -1.}, -r[a, axis+2], -r[a, axis+2])
        for a, b in [(i, j), (j, i)]:
            row({int(b+tangent*n): 1., int(a+tangent*n): -1.}, -np.inf,
                r[a, tangent+2]-.0001*min(r[i, tangent+2], r[j, tangent+2]))

    satisfied = boundary_satisfied(r, flags)
    if target[0] == 'boundary': satisfied[target[1]] = True
    for i in np.flatnonzero(satisfied):
        for bit, axis, top in [(1, 0, False), (2, 0, True), (4, 1, True), (8, 1, False)]:
            if int(flags[i, 4]) & bit:
                value = high[axis]-r[i, axis+2] if top else low[axis]
                row({int(i+axis*n): 1.}, value, value)
    tree, hard = contact_tree(r, q)
    for (i, j), connected in zip(tree, hard):
        if connected:
            gap = [r[j, 0]-r[i, 0]-r[i, 2], r[i, 0]-r[j, 0]-r[j, 2],
                   r[j, 1]-r[i, 1]-r[i, 3], r[i, 1]-r[j, 1]-r[j, 3]]
            contact(i, j, int(np.abs(gap).argmin()))
    if target[0] == 'group': contact(target[1], target[2], target[3])
    for i in range(n):
        for j in range(i+1, n):
            possible = []; certain = False
            for c, (a, b, axis) in enumerate([(i, j, 0), (j, i, 0), (i, j, 1), (j, i, 1)]):
                if lower[b, axis]-upper[a, axis]-r[a, axis+2] >= -1e-12: certain = True; break
                if upper[b, axis]-lower[a, axis]-r[a, axis+2] >= -1e-10: possible.append((a, b, axis))
            if certain: continue
            if not possible: return [], dict(status='empty_direction')
            if len(possible) == 1:
                a, b, axis = possible[0]
                row({int(a+axis*n): 1., int(b+axis*n): -1.}, -np.inf, -r[a, axis+2])
            else:
                binaries = []
                for a, b, axis in possible:
                    z = len(lb); lb.append(0.); ub.append(1.); integrality.append(highspy.HighsVarType.kInteger); binaries.append(z)
                    M = max(1e-8, upper[a, axis]-lower[b, axis]+r[a, axis+2])
                    row({int(a+axis*n): 1., int(b+axis*n): -1., z: M}, -np.inf, M-r[a, axis+2])
                row({z: 1. for z in binaries}, 1., 1.)
    size = len(lb); binary_count = size-2*n-1
    if binary_count > 600: return [], dict(status='binary_safety_limit', binaries=binary_count)
    before = primitives(r, q)
    row({wire: 1.}, -np.inf, before[0]*np.exp(.8/q.maximum))
    planes = []; witness = r; outputs = []; statuses = []
    for _ in range(4):
        actual, gradient = wire_plane(witness, q, np.full(n, -1), size)
        point = np.zeros(size); point[:2*n] = witness[:, :2].T.reshape(-1)
        terms = {int(i): float(gradient[i]) for i in np.flatnonzero(gradient)}; terms[wire] = -1.
        planes.append((terms, -np.inf, float(np.dot(gradient, point)-actual)))
        ar, ac, av, lo, hi = [], [], [], [], []
        for ir, (terms, left, right) in enumerate(rows+planes):
            lo.append(left); hi.append(right)
            for col, value in terms.items(): ar.append(ir); ac.append(col); av.append(value)
        a = sparse.csc_matrix((av, (ar, ac)), shape=(len(lo), size))
        remaining = deadline-time.perf_counter()
        if remaining < .005: break
        lp = highspy.HighsLp(); lp.num_col_ = size; lp.num_row_ = len(lo)
        cost = np.zeros(size); cost[wire] = 1/max(before[0], 1e-9)
        lp.col_cost_ = cost; lp.col_lower_ = np.array(lb); lp.col_upper_ = np.array(ub)
        lp.row_lower_ = np.array(lo); lp.row_upper_ = np.array(hi); lp.integrality_ = integrality
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = a.indptr; lp.a_matrix_.index_ = a.indices; lp.a_matrix_.value_ = a.data
        solver = highspy.Highs(); solver.setOptionValue('output_flag', False)
        solver.setOptionValue('threads', 2); solver.setOptionValue('parallel', 'off')
        solver.setOptionValue('random_seed', 20261011); solver.setOptionValue('time_limit', max(.005, remaining))
        solver.setOptionValue('mip_feasibility_tolerance', 1e-9)
        solver.setOptionValue('primal_feasibility_tolerance', 1e-9)
        solver.passModel(lp); solver.run(); solution = solver.getSolution()
        statuses.append(solver.modelStatusToString(solver.getModelStatus()))
        if not solution.value_valid: break
        x = np.asarray(solution.col_value)
        candidate = r.copy(); candidate[:, :2] = x[:2*n].reshape(2, n).T
        candidate[anchored] = known[anchored]; outputs.append(candidate); witness = candidate
        if q.wire(candidate) <= x[wire]+max(1e-8, before[0]*1e-5): break
    return outputs, dict(target=target, statuses=statuses, binaries=binary_count)


def repair_soft(rectangles, areas, flags, known, b2b, p2b, pins, budget):
    started = time.perf_counter(); deadline = started+budget
    areas, flags, known, b2b, p2b, pins = [np.asarray(x, dtype=float) for x in (areas, flags, known, b2b, p2b, pins)]
    best = np.asarray(rectangles, dtype=float).copy(); original = best.copy(); scale = np.sqrt(areas.sum())
    quality = LayoutQuality(areas, flags, b2b, p2b, pins)
    q = LayoutQuality(areas/scale**2, flags, b2b, p2b, pins/scale)
    before_all = primitives(best, quality); stages = []; accepted = 0
    targets = []
    satisfied = boundary_satisfied(best, flags)
    for i in np.flatnonzero(~satisfied & ~(flags[:, 1] > 0)):
        targets.append(('boundary', int(i)))
    tree, hard = contact_tree(best, quality)
    for (i, j), connected in zip(tree, hard):
        if connected: continue
        gap = np.array([best[j, 0]-best[i, 0]-best[i, 2], best[i, 0]-best[j, 0]-best[j, 2],
                        best[j, 1]-best[i, 1]-best[i, 3], best[i, 1]-best[j, 1]-best[j, 3]])
        for c in np.argsort(abs(gap))[:2]: targets.append(('group', int(i), int(j), int(c)))
    for target in targets[:4]:
        if time.perf_counter() >= deadline: break
        raw, diagnostic = propose(best/scale, flags, known/scale, q, target, deadline)
        before = primitives(best, quality); winner = None; winning = (1., 0.)
        tree, _ = contact_tree(best, quality)
        for output in raw:
            candidate = emit(output*scale, flags, known, np.ones(len(best), dtype=bool), original)
            for option in [candidate, snap_tree(candidate, flags, tree)]:
                if not valid_layout(option, areas, flags, known): continue
                after = primitives(option, quality); bound = quality_bound(before, after, quality.maximum)
                rank = (bound, np.log(max(after[0], 1e-12)/max(before[0], 1e-12))+np.log(after[1]/before[1]))
                if bound <= 1. and rank < winning: winner = option; winning = rank
        diagnostic['accepted'] = winner is not None; stages.append(diagnostic)
        if winner is not None: best = winner; accepted += 1
    return best.tolist(), dict(accepted=accepted, stages=stages, seconds=time.perf_counter()-started,
        budget=budget, quality_multiplier_bound=quality_bound(before_all, primitives(best, quality), quality.maximum))
