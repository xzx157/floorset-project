"""Sparse IRLS-QP compaction of a hard-feasible layout using input-only objectives."""

import math
import numpy as np
from scipy import sparse
import osqp


def compact(rectangles, flags, quality, valid, emit, rounds=12):
    best = rectangles.copy()
    best_score = quality(best)
    accepted = 0
    scale = math.sqrt(quality.area)
    active = set()
    for iteration in range(rounds):
        r = best/scale
        n = len(r)
        low, high = r[:, :2].min(0), (r[:, :2]+r[:, 2:]).max(0)
        width, height = high-low
        left, right, bottom, top = range(2*n, 2*n+4)
        c = [0.]*(2*n+4)
        c[left], c[right] = -.5*height, .5*height
        c[bottom], c[top] = -.5*width, .5*width
        bounds = [(low[0]-2*(width+1), high[0]+2*(width+1))]*n
        bounds += [(low[1]-2*(height+1), high[1]+2*(height+1))]*n
        bounds += [(None, None)]*4
        rows, cols, values, rhs = [], [], [], []
        erows, ecols, evalues, erhs = [], [], [], []

        def constrain(terms, target, equality=False):
            rr, cc, vv, bb = (erows, ecols, evalues, erhs) if equality else (rows, cols, values, rhs)
            row = len(bb)
            for column, value in terms.items():
                rr.append(row); cc.append(column); vv.append(value)
            bb.append(target)

        for i in range(n):
            if flags[i, 1] > 0:
                bounds[i] = (r[i, 0], r[i, 0])
                bounds[n+i] = (r[i, 1], r[i, 1])
            constrain({left: 1, i: -1}, 0.)
            constrain({i: 1, right: -1}, -r[i, 2])
            constrain({bottom: 1, n+i: -1}, 0.)
            constrain({n+i: 1, top: -1}, -r[i, 3])
            code = int(flags[i, 4])
            distances = (r[i, 0]-low[0], high[0]-r[i, 0]-r[i, 2],
                         high[1]-r[i, 1]-r[i, 3], r[i, 1]-low[1])
            equations = [({i: 1, left: -1}, 0.), ({right: 1, i: -1}, r[i, 2]),
                         ({top: 1, n+i: -1}, r[i, 3]), ({n+i: 1, bottom: -1}, 0.)]
            for bit, distance, (terms, target) in zip((1, 2, 4, 8), distances, equations):
                if code & bit and abs(distance)*scale < 1e-7:
                    constrain(terms, target, True)
        for i in range(n):
            for j in range(i+1, n):
                a, b = r[i], r[j]
                gaps = np.array([b[0]-a[0]-a[2], a[0]-b[0]-b[2],
                                 b[1]-a[1]-a[3], a[1]-b[1]-b[3]])
                direction = int(gaps.argmax())
                first, second = (i, j) if direction in (0, 2) else (j, i)
                axis = int(direction >= 2)
                offset = axis*n
                if gaps.max() < .025 or (i, j) in active:
                    active.add((i, j))
                    constrain({first+offset: 1, second+offset: -1}, -r[first, 2+axis])
                overlap = np.minimum(a[:2]+a[2:], b[:2]+b[2:])-np.maximum(a[:2], b[:2])
                if flags[i, 3] > 0 and flags[i, 3] == flags[j, 3] and (overlap >= -1e-12).all() and overlap.max() > 1e-10:
                    contact = int(np.abs(gaps).argmin())
                    first, second = (i, j) if contact in (0, 2) else (j, i)
                    axis = int(contact >= 2)
                    offset = axis*n
                    constrain({second+offset: 1, first+offset: -1}, r[first, 2+axis], True)
                    tangent = 1-axis
                    margin = min(overlap[tangent]/2, min(a[2+tangent], b[2+tangent])*.01)
                    for first, second in ((i, j), (j, i)):
                        constrain({second+tangent*n: 1, first+tangent*n: -1}, r[first, 2+tangent]-margin)
        size = len(c)
        matrix = np.eye(size)*1e-6
        linear = np.array(c)
        initial = np.r_[r[:, :2].T.reshape(-1), low[0], high[0], low[1], high[1]]
        linear -= 1e-6*initial
        coefficient = .5*scale/max(quality.wire_reference, 1e-8)
        centers = r[:, :2]+r[:, 2:]/2
        for axis in (0, 1):
            i, j = quality.first, quality.second
            delta = centers[i, axis]-centers[j, axis]
            h = coefficient*quality.weights/np.maximum(abs(delta), .005)
            first, second = i+axis*n, j+axis*n
            np.add.at(matrix, (first, first), h)
            np.add.at(matrix, (second, second), h)
            np.add.at(matrix, (first, second), -h)
            np.add.at(matrix, (second, first), -h)
            constant = (r[i, 2+axis]-r[j, 2+axis])/2
            np.add.at(linear, first, h*constant)
            np.add.at(linear, second, -h*constant)
            i = quality.pin_modules
            constant = r[i, 2+axis]/2-quality.pin_coordinates[:, axis]/scale
            delta = r[i, axis]+constant
            h = coefficient*quality.pin_weights/np.maximum(abs(delta), .005)
            first = i+axis*n
            np.add.at(matrix, (first, first), h)
            np.add.at(linear, first, h*constant)
        a = sparse.csc_matrix((values, (rows, cols)), shape=(len(rhs), size))
        eq = sparse.csc_matrix((evalues, (erows, ecols)), shape=(len(erhs), size))
        constraint = sparse.vstack([a, eq, sparse.eye(size)], format='csc')
        lower = np.r_[np.full(len(rhs), -np.inf), erhs,
                      [lo if lo is not None else -np.inf for lo, hi in bounds]]
        upper = np.r_[rhs, erhs, [hi if hi is not None else np.inf for lo, hi in bounds]]
        solver = osqp.OSQP()
        solver.setup(P=sparse.csc_matrix(np.triu(matrix)), q=linear, A=constraint,
                     l=lower, u=upper, verbose=False, eps_abs=1e-9, eps_rel=1e-9,
                     max_iter=6000, polishing=True, time_limit=.5)
        solver.warm_start(x=initial)
        result = solver.solve()
        if result.x is None or result.info.status_val not in (1, 2):
            break
        candidate = best.copy()
        candidate[:, :2] = result.x[:2*n].reshape(2, n).T*scale
        candidate = emit(candidate)
        if not valid(candidate):
            overlap = np.minimum(candidate[:, None, :2]+candidate[:, None, 2:],
                                 candidate[None, :, :2]+candidate[None, :, 2:]) - np.maximum(
                                     candidate[:, None, :2], candidate[None, :, :2])
            violated = set(zip(*np.where(np.triu((overlap > 1e-6).all(-1), 1))))
            new = violated-active
            if new:
                active.update(new)
                continue
            break
        score = quality(candidate)
        if score >= best_score-1e-7:
            break
        best, best_score = candidate, score
        accepted += 1
        if accepted >= 4:
            break
    return best, best_score, accepted
