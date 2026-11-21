"""Input-only joint-shape convex neighborhoods, guarded by actual geometry."""

import time
import json
from pathlib import Path
import numpy as np
from scipy import sparse
import clarabel

from .geometry import shared_shapes, valid_layout, emit
from .kernels import LayoutQuality, separation_pairs
from .topology import reduce_pairs
from .polish import primitives, quality_bound, contact_tree
from .proxy import references
from .legalize import snap_tree
CALIBRATION = json.loads((Path(__file__).parent/"PROXY_CALIBRATION.json").read_text())


def wire_plane(rectangles, quality, shape_index, size):
    """Exact value and a supporting subgradient in position/shared-shape variables."""
    n = len(rectangles)
    centers = rectangles[:, :2] + rectangles[:, 2:]/2
    g = np.zeros((n, 2))
    d = centers[quality.first]-centers[quality.second]
    v = np.sign(d)*quality.weights[:, None]
    np.add.at(g, quality.first, v)
    np.add.at(g, quality.second, -v)
    d = centers[quality.pin_modules]-quality.pin_coordinates
    np.add.at(g, quality.pin_modules, np.sign(d)*quality.pin_weights[:, None])
    gradient = np.zeros(size)
    gradient[:2*n] = g.T.reshape(-1)
    for i in range(n):
        if shape_index[i] >= 0:
            gradient[2*n+2*shape_index[i]:2*n+2*shape_index[i]+2] += .5*g[i]
    return quality.wire(rectangles), gradient


def boundary_satisfied(r, flags):
    low = r[:, :2].min(0); high = (r[:, :2]+r[:, 2:]).max(0)
    gaps = np.c_[r[:, 0]-low[0], r[:, 0]+r[:, 2]-high[0],
                 r[:, 1]+r[:, 3]-high[1], r[:, 1]-low[1]]
    return ((np.abs(gaps) < 1e-6) | ((flags[:, 4, None].astype(int) & [1, 2, 4, 8]) == 0)).all(-1)


def neighborhood(r, areas, flags, known, index, groups, q, mode, deadline, mib_violations=0, relaxed_shapes=False, reference=None, wire_cap=0., area_cap=0.):
    """SOCP + Kelley cuts; infeasible/unfinished relaxations never become output."""
    if reference is None: reference = r
    n, k = len(r), len(groups)
    size = 2*n+2*k+5
    L, R, B, T, wire = range(size-5, size)
    current = np.zeros(size)
    current[:2*n] = r[:, :2].T.reshape(-1)
    for g, members in enumerate(groups): current[2*n+2*g:2*n+2*g+2] = r[members[0], 2:]
    low = r[:, :2].min(0); high = (r[:, :2]+r[:, 2:]).max(0)
    current[[L, R, B, T]] = [low[0], high[0], low[1], high[1]]
    before = primitives(reference, q); current[wire] = before[0]
    # In each mode, exact existing contacts and satisfied boundary modules persist.
    tree, hard = contact_tree(r, q)
    satisfied = boundary_satisfied(reference, flags)
    all_boundary = mode in (0, 1, 4)
    all_contacts = mode in (0, 1, 3, 5)
    alternate = mode in (1, 4, 5, 7)
    pair = separation_pairs(r, flags, np.zeros((n, n, 4)), True, False, False)
    ii, jj, choices = pair
    gaps = np.c_[r[jj, 0]-r[ii, 0]-r[ii, 2], r[ii, 0]-r[jj, 0]-r[jj, 2],
                 r[jj, 1]-r[ii, 1]-r[ii, 3], r[ii, 1]-r[jj, 1]-r[jj, 3]]
    if alternate:
        roles = flags[:, 4].astype(int).copy()
        roles[~satisfied & (not all_boundary)] = 0
        forbidden = np.c_[(roles[ii]&2)|(roles[jj]&1), (roles[ii]&1)|(roles[jj]&2),
                          (roles[ii]&4)|(roles[jj]&8), (roles[ii]&8)|(roles[jj]&4)].astype(bool)
        scores = gaps.copy(); scores[forbidden] = -np.inf
        if (~np.isfinite(scores).any(-1)).any(): return [], dict(status='incompatible_boundary_topology')
        if mode in (5, 7):
            # Prefer the other currently valid diagonal direction; current r witnesses feasibility.
            legal = (gaps >= -1e-10) & ~forbidden
            select = np.where(legal, -gaps, -np.inf).argmax(-1)
            usable = legal.any(-1)
            choices = np.where(usable, select, scores.argmax(-1))
        else:
            rx = ((roles&2)>0).astype(int)-((roles&1)>0)
            ry = ((roles&4)>0).astype(int)-((roles&8)>0)
            role_order = np.c_[rx[ii]<rx[jj], rx[ii]>rx[jj], ry[ii]<ry[jj], ry[ii]>ry[jj]]
            use = role_order.any(-1)
            preferred = np.where(role_order | ~use[:, None], scores, -np.inf)
            feasible = np.isfinite(preferred).any(-1)
            choices = np.where(feasible, preferred.argmax(-1), scores.argmax(-1))
    lookup = {(int(i), int(j)): p for p, (i, j) in enumerate(zip(ii, jj))}
    contact_directions = []
    for (i, j), connected in zip(tree, hard):
        p = lookup.get((min(int(i), int(j)), max(int(i), int(j))))
        a, b = r[i], r[j]
        v = np.array([b[0]-a[0]-a[2], a[0]-b[0]-b[2], b[1]-a[1]-a[3], a[1]-b[1]-b[3]])
        c = int(abs(v).argmin()) if connected else int(v.argmax())
        contact_directions.append(c)
        if (connected or all_contacts) and p is not None:
            choices[p] = c if i < j else c ^ 1
    required = reduce_pairs(n, ii, jj, choices)
    if required is None: return [], dict(status='cyclic_topology')
    eq, le, cones, soc = [], [], [], []

    def row(terms, rhs, equality=False): (eq if equality else le).append((terms, float(rhs)))

    def dim(terms, i, axis, coefficient=1.):
        if index[i] < 0: return coefficient*r[i, axis+2]
        col = 2*n+2*index[i]+axis
        terms[col] = terms.get(col, 0.)+coefficient
        return 0.

    for i in range(n):
        for axis, lo, hi in [(0, L, R), (1, B, T)]:
            p = int(i+axis*n)
            row({p: -1., lo: 1.}, 0.)
            terms = {p: 1., hi: -1.}; constant = dim(terms, i, axis)
            row(terms, -constant)
            if flags[i, 1] > 0: row({p: 1.}, known[i, axis], True)
        if satisfied[i] or all_boundary:
            for bit, axis, frame, upper in [(1, 0, L, False), (2, 0, R, True), (4, 1, T, True), (8, 1, B, False)]:
                if int(flags[i, 4]) & bit:
                    terms = {int(i+axis*n): 1., frame: -1.}
                    constant = dim(terms, i, axis) if upper else 0.
                    row(terms, -constant, True)
    row({L: -1.}, 0.); row({B: -1.}, 0.); row({wire: -1.}, 0.)
    for i, j, c in zip(ii[required], jj[required], choices[required]):
        a, b = (i, j) if c in (0, 2) else (j, i); axis = int(c >= 2)
        terms = {int(a+axis*n): 1., int(b+axis*n): -1.}
        constant = dim(terms, a, axis); row(terms, -constant)
    for (i, j), connected, c in zip(tree, hard, contact_directions):
        if not (connected or all_contacts): continue
        a, b = (i, j) if c in (0, 2) else (j, i); axis = int(c >= 2); tangent = 1-axis
        terms = {int(a+axis*n): 1., int(b+axis*n): -1.}
        constant = dim(terms, a, axis); row(terms, -constant, True)
        # Tiny positive overlap keeps rectangle-union connectivity, excluding point contact.
        old_overlap = min(r[i, tangent]+r[i, 2+tangent], r[j, tangent]+r[j, 2+tangent])-max(r[i, tangent], r[j, tangent])
        margin = min(max(old_overlap/2, 0.), .0001*min(r[i, 2+tangent], r[j, 2+tangent])) if connected else .0001*min(r[i, 2+tangent], r[j, 2+tangent])
        for a, b in [(i, j), (j, i)]:
            terms = {int(b+tangent*n): 1., int(a+tangent*n): -1.}
            constant = dim(terms, a, tangent, -1.); row(terms, -margin-constant)
    for g, members in enumerate(groups):
        w, h = 2*n+2*g, 2*n+2*g+1
        lower = float(np.max(.990005*areas[members])); upper = float(np.min(1.009995*areas[members]))
        if lower > upper: return [], dict(status='incompatible_shared_area')
        ratio = r[members[0], 2]/r[members[0], 3]
        soc.append([({w: -1., h: -1.}, 0.), ({w: -1., h: 1.}, 0.), ({}, 2*np.sqrt(lower))])
        if not relaxed_shapes:
            soc.append([({}, np.sqrt(2*upper)), ({w: -1/np.sqrt(ratio)}, 0.), ({h: -np.sqrt(ratio)}, 0.)])
    # The shape and frame ellipses are conservative exact product upper bounds.
    ref_extent = (reference[:, :2]+reference[:, 2:]).max(0)-reference[:, :2].min(0)
    W, H = ref_extent; ratio = W/H
    repair_soft = mode in (0, 1, 3, 4, 5)
    objective_wire = mode in (2, 5, 6, 7)
    mib = mib_violations
    movable = max(0, before[2]-mib)
    allowance = np.exp(movable/max(1, q.maximum)) if repair_soft else 1.
    # Geometry growth is merely a search allowance; the independent output guard is authoritative.
    allowance = min(1.08, allowance)
    cap = max(before[1]*allowance, area_cap if objective_wire else 0.)
    soc.append([({}, np.sqrt(2*cap)), ({R: -1/np.sqrt(ratio), L: 1/np.sqrt(ratio)}, 0.),
                ({T: -np.sqrt(ratio), B: np.sqrt(ratio)}, 0.)])
    row({wire: 1.}, max(before[0]*allowance*(1.-1e-7), wire_cap if not objective_wire else 0.))
    linear = np.zeros(size)
    if objective_wire: linear[wire] = 1/max(before[0], 1e-8)
    else: linear[[L, R, B, T]] = [-H, H, -W, W]/np.maximum(before[1], 1e-8)
    if relaxed_shapes:
        for g, members in enumerate(groups):
            w, h = 2*n+2*g, 2*n+2*g+1
            linear[w] += .05/max(1, k)/r[members[0], 2]
            linear[h] += .05/max(1, k)/r[members[0], 3]
    # Small center regularization stabilizes ties without dominating actual objectives.
    p = sparse.eye(size, format='csc')*1e-7
    linear -= 1e-7*current
    planes = []; outputs = []; statuses = []
    witness = r
    for cut in range(6):
        value, gradient = wire_plane(witness, q, index, size)
        point = current.copy(); point[:2*n] = witness[:, :2].T.reshape(-1)
        for g, members in enumerate(groups): point[2*n+2*g:2*n+2*g+2] = witness[members[0], 2:]
        terms = {int(i): float(gradient[i]) for i in np.flatnonzero(gradient)}
        terms[wire] = -1.
        planes.append((terms, float(np.dot(gradient, point)-value)))
        entries = eq+le+planes
        cones = []
        if eq: cones.append(clarabel.ZeroConeT(len(eq)))
        cones.append(clarabel.NonnegativeConeT(len(le)+len(planes)))
        for block in soc: entries.extend(block); cones.append(clarabel.SecondOrderConeT(3))
        ar, ac, av = [], [], []
        targets = []
        for ir, (terms, target) in enumerate(entries):
            targets.append(target)
            for col, coefficient in terms.items(): ar.append(ir); ac.append(col); av.append(coefficient)
        remaining = deadline-time.perf_counter()
        if remaining <= .002: break
        a = sparse.csc_matrix((av, (ar, ac)), shape=(len(entries), size))
        settings = clarabel.DefaultSettings(); settings.verbose = False; settings.max_iter = 65
        settings.tol_feas = 1e-10; settings.tol_gap_abs = 1e-9; settings.tol_gap_rel = 1e-9
        settings.time_limit = max(.01, remaining)
        solver = clarabel.DefaultSolver(p, linear, a, np.array(targets), cones, settings)
        solution = solver.solve(); statuses.append(str(solution.status))
        if str(solution.status) not in ('Solved', 'AlmostSolved'): break
        x = np.asarray(solution.x)
        candidate = r.copy(); candidate[:, :2] = x[:2*n].reshape(2, n).T
        for g, members in enumerate(groups): candidate[members, 2:] = x[2*n+2*g:2*n+2*g+2]
        candidate[flags[:, 1] > 0] = known[flags[:, 1] > 0]
        outputs.append(candidate.copy()); witness = candidate
        actual_wire = q.wire(candidate)
        if actual_wire <= x[wire]+max(1e-8, before[0]*2e-5): break
    return outputs, dict(mode=mode, statuses=statuses, cuts=len(statuses), all_boundary=all_boundary, all_contacts=all_contacts)


def refine(rectangles, areas, flags, known, b2b, p2b, pins, budget, neural_rectangles=None):
    started = time.perf_counter(); deadline = started+budget
    areas, flags, known, b2b, p2b, pins = [np.asarray(x, dtype=float) for x in (areas, flags, known, b2b, p2b, pins)]
    best = np.asarray(rectangles, dtype=float).copy(); original = best.copy()
    scale = np.sqrt(areas.sum())
    quality = LayoutQuality(areas, flags, b2b, p2b, pins)
    q = LayoutQuality(areas/scale**2, flags, b2b, p2b, pins/scale)
    _, index, groups = shared_shapes(best, areas, flags, known)
    if neural_rectangles is None: raise ValueError('Reference proxy requires original Transformer output, not legalized output')
    predicted_wire, predicted_area = references(neural_rectangles, areas, flags, b2b, p2b, pins, CALIBRATION)
    quality.wire_reference = predicted_wire*.98
    proxy_area = predicted_area*.995
    def proxy_cost(pr):
        return (1+.5*(max(0., pr[0]/quality.wire_reference-1)+max(0., pr[1]/proxy_area-1)))*np.exp(2*pr[2]/quality.maximum)
    before_all = primitives(best, quality); stages = []; accepted = 0; risk_accepted = 0
    for mode in [0, 2, 7, 6, 4, 3, 1, 5]:
        if time.perf_counter() >= deadline: break
        r = best/scale
        outputs, diagnostic = neighborhood(r, areas/scale**2, flags, known/scale, index, groups, q, mode, deadline,
            sum(len({tuple(x) for x in np.round(best[members, 2:], 4)})-1 for members in quality.groups[2]),
            wire_cap=max(q.wire(r), predicted_wire*.96/scale),
            area_cap=max(float(np.prod((r[:, :2]+r[:, 2:]).max(0)-r[:, :2].min(0))), predicted_area*.985/scale**2))
        if not outputs and mode in (0, 1, 3, 4) and time.perf_counter() < deadline:
            # Discover shape ratios without the conservative upper ellipse, then restore
            # exact area bounds at those ratios. The relaxed result is never emitted.
            mib = sum(len({tuple(x) for x in np.round(best[members, 2:], 4)})-1 for members in quality.groups[2])
            latent, restore = neighborhood(r, areas/scale**2, flags, known/scale, index, groups, q, mode,
                                          deadline, mib, relaxed_shapes=True)
            diagnostic['shape_discovery'] = restore
            if latent and time.perf_counter() < deadline:
                outputs, restored = neighborhood(latent[-1], areas/scale**2, flags, known/scale, index, groups,
                                                 q, mode, deadline, mib, reference=r)
                diagnostic['area_restoration'] = restored
        stage_before = primitives(best, quality); old_proxy = proxy_cost(stage_before); winning = (old_proxy, 1., 0.); winner = None; winner_risk = False
        for raw in outputs:
            candidate = emit(raw*scale, flags, known, index < 0, original)
            tree, hard = contact_tree(candidate, quality)
            options = [candidate, snap_tree(candidate, flags, tree)]
            for option in options:
                if not valid_layout(option, areas, flags, known): continue
                after = primitives(option, quality); bound = quality_bound(stage_before, after, quality.maximum)
                strict = after[0] < stage_before[0]-1e-9 or after[1] < stage_before[1]-1e-8 or after[2] < stage_before[2]
                estimated = proxy_cost(after)
                rank = (estimated, bound, np.log(max(after[0], 1e-12)/max(stage_before[0], 1e-12)) + np.log(after[1]/stage_before[1]))
                safe = bound <= 1.
                proxy_improvement = estimated < old_proxy-.0005 and after[2] <= stage_before[2]
                if rank < winning and strict and (safe or proxy_improvement):
                    winner = option; winning = rank; winner_risk = not safe
        diagnostic['accepted'] = winner is not None; diagnostic['quality_bound'] = winning[1]; diagnostic['proxy_risk_accepted'] = winner_risk
        stages.append(diagnostic)
        if winner is not None: best = winner; accepted += 1; risk_accepted += int(winner_risk)
    return best.tolist(), dict(accepted=accepted, proxy_risk_accepted=risk_accepted, predicted_wire=predicted_wire, predicted_area=predicted_area, original_primitives=before_all, final_primitives=primitives(best, quality),
        quality_multiplier_bound=quality_bound(before_all, primitives(best, quality), quality.maximum),
        budget=budget, seconds=time.perf_counter()-started, stages=stages)
