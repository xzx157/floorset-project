"""Joint refinement with an exact weighted Manhattan-distance epigraph."""

import math
import time

import clarabel
import numpy as np
from scipy import sparse

from ..v020_refined_reference.geometry import emit, shared_shapes, valid_layout
from ..v020_refined_reference.kernels import LayoutQuality
from ..v020_refined_reference.legalize import snap_tree
from ..v020_refined_reference.neighborhood import CALIBRATION, boundary_satisfied
from ..v020_refined_reference.polish import contact_tree, primitives, quality_bound
from ..v020_refined_reference.proxy import references
from ..v020_refined_reference.topology import reduce_pairs
from .sweep import sweep

from project.ml.layout_refinement.experiments.versions.v052_legalize_topology_geometry_ab.pipeline import geometry_a
from project.ml.layout_refinement.geometry import check_layout


SHAPE_SECONDS_PER_BLOCK = .003
EXACT_SECONDS_PER_BLOCK = .0028
CENTER_RADIUS = .015
MAX_EXACT_PASSES = 2


class ConicRows:
    """Accumulate affine rows in Clarabel's A x + s = b convention."""

    def __init__(self):
        self.equalities = []
        self.inequalities = []
        self.second_order = []

    def add(self, terms, rhs, *, equality=False):
        (self.equalities if equality else self.inequalities).append((terms, rhs))

    def matrix(self, size):
        rows, cones = [], []
        if self.equalities:
            rows.extend(self.equalities)
            cones.append(clarabel.ZeroConeT(len(self.equalities)))
        if self.inequalities:
            rows.extend(self.inequalities)
            cones.append(clarabel.NonnegativeConeT(len(self.inequalities)))
        for block in self.second_order:
            rows.extend(block)
            cones.append(clarabel.SecondOrderConeT(len(block)))
        rr, cc, vv = [], [], []
        for row, (terms, _) in enumerate(rows):
            for col, value in terms.items():
                if value:
                    rr.append(row)
                    cc.append(col)
                    vv.append(value)
        matrix = sparse.csc_matrix((vv, (rr, cc)), shape=(len(rows), size))
        return matrix, np.asarray([rhs for _, rhs in rows]), cones


def pair_gaps(r, first, second):
    a, b = r[first], r[second]
    return np.column_stack((b[:, 0] - a[:, 0] - a[:, 2], a[:, 0] - b[:, 0] - b[:, 2],
                            b[:, 1] - a[:, 1] - a[:, 3], a[:, 1] - b[:, 1] - b[:, 3]))


def separation(r, flags, boundary, contacts, alternate, tolerance):
    n = len(r)
    i, j = np.triu_indices(n, 1)
    mobile = (flags[i, 1] == 0) | (flags[j, 1] == 0)
    i, j = i[mobile], j[mobile]
    gaps = pair_gaps(r, i, j)
    roles = np.where(boundary, flags[:, 4], 0)
    a, b = roles[i], roles[j]
    forbidden = np.column_stack(((a & 2) | (b & 1), (a & 1) | (b & 2),
                                 (a & 4) | (b & 8), (a & 8) | (b & 4))).astype(bool)
    score = np.where(forbidden, -np.inf, gaps)
    if alternate:
        legal = (gaps >= -tolerance) & ~forbidden
        score = np.where(legal.any(axis=1, keepdims=True), np.where(legal, -gaps, -np.inf), score)
    if (~np.isfinite(score).any(axis=1)).any():
        return None
    choices = score.argmax(axis=1)
    if contacts:
        lookup = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(i, j))}
        for a, b, direction in contacts:
            index = lookup.get((a, b))
            if index is not None:
                if forbidden[index, direction]:
                    return None
                choices[index] = direction
    reduced = reduce_pairs(n, i, j, choices)
    if reduced is None:
        return None
    i, j, choices = i[reduced], j[reduced], choices[reduced]
    order = np.empty((2, n, n), dtype=bool)
    for axis in (0, 1):
        matrix = order[axis]
        matrix.fill(False)
        keep = choices // 2 == axis
        forward = choices[keep] % 2 == 0
        source = np.where(forward, i[keep], j[keep])
        end = np.where(forward, j[keep], i[keep])
        matrix[source, end] = True
        for k in range(n):
            matrix |= matrix[:, k, None] & matrix[None, k, :]
    return zip(i, j, choices), order


def _active_contacts(r, quality):
    tree, touching = contact_tree(r, quality)
    tree = tree[np.asarray(touching, dtype=bool)]
    gaps = pair_gaps(r, tree[:, 0], tree[:, 1])
    return tuple((int(i), int(j), int(direction))
                 for (i, j), direction in zip(tree, abs(gaps).argmin(axis=1)))


def _optimize(problem, layout, quality, reference, *, alternate, deadline):
    areas, flags, known = problem.area_targets, problem.constraints, problem.target_positions
    n = len(layout)
    scale = math.sqrt(areas.sum())
    r = layout / scale
    _, index, groups = shared_shapes(layout, areas, flags, known)
    boundary = boundary_satisfied(layout, flags)
    contacts = _active_contacts(layout, quality)
    topology = separation(r, flags, boundary, contacts, alternate, 1e-7 / scale)
    if topology is None:
        return (), "topology"
    pairs, order = topology

    start = 2 * n
    frame = start + 2 * len(groups)
    left, right, bottom, top, wire_excess, area_excess = range(frame, frame + 6)
    wire_start = area_excess + 1
    centers = r[:, :2] + .5 * r[:, 2:]
    reach = np.where(flags[:, 1] > 0, 0., CENTER_RADIUS)
    # Repeated terms with the same endpoints have one shared absolute value.
    endpoints = np.sort(np.column_stack((quality.first, quality.second)), axis=1)
    endpoints, ids = np.unique(endpoints, axis=0, return_inverse=True)
    weights = np.bincount(ids, weights=quality.weights)
    first, second = endpoints.T
    keep = first != second
    first, second, weights = first[keep], second[keep], weights[keep]
    pin_edges, ids = np.unique(np.column_stack((quality.pin_modules, quality.pin_coordinates)),
                               axis=0, return_inverse=True)
    modules, pins = pin_edges[:, 0].astype(int), pin_edges[:, 1:] / scale
    pin_weights = np.bincount(ids, weights=quality.pin_weights)
    b2b_delta = centers[first] - centers[second]
    p2b_delta = centers[modules] - pins
    ordered = np.where(order[:, first, second].T, -1., order[:, second, first].T.astype(float))
    near_b2b = (ordered == 0.) & (abs(b2b_delta) <= (reach[first] + reach[second] + 1e-10)[:, None])
    near_p2b = abs(p2b_delta) <= (reach[modules] + 1e-10)[:, None]
    size = wire_start + np.count_nonzero(near_b2b) + np.count_nonzero(near_p2b)
    rows = ConicRows()
    rows.add({left: -1.}, 0.)
    rows.add({bottom: -1.}, 0.)
    rows.add({wire_excess: -1.}, 0.)
    rows.add({area_excess: -1.}, 0.)

    def add_dimension(terms, i, axis, weight):
        if index[i] < 0:
            return weight * r[i, 2 + axis]
        col = start + 2 * index[i] + axis
        terms[col] = terms.get(col, 0.) + weight
        return 0.

    for i in range(n):
        for axis, lo, hi, lo_bit, hi_bit in ((0, left, right, 1, 2), (1, bottom, top, 8, 4)):
            coord = 2 * i + axis
            lower = {coord: -1., lo: 1.}
            upper = {coord: 1., hi: -1.}
            offset = add_dimension(upper, i, axis, 1.)
            rows.add(lower, 0., equality=bool(boundary[i] and flags[i, 4] & lo_bit))
            rows.add(upper, -offset, equality=bool(boundary[i] and flags[i, 4] & hi_bit))
            if flags[i, 1]:
                rows.add({coord: 1.}, known[i, axis] / scale, equality=True)
            else:
                terms = {coord: 1.}
                center_offset = add_dimension(terms, i, axis, .5)
                center = centers[i, axis] - center_offset
                rows.add(terms, center + reach[i])
                rows.add({k: -v for k, v in terms.items()}, -center + reach[i])

    def precedes(a, b, axis, equality=False):
        terms = {2 * a + axis: 1., 2 * b + axis: -1.}
        offset = add_dimension(terms, a, axis, 1.)
        rows.add(terms, -offset, equality=equality)

    for i, j, choice in pairs:
        a, b = (i, j) if choice % 2 == 0 else (j, i)
        precedes(a, b, int(choice >= 2))
    for i, j, choice in contacts:
        a, b = (i, j) if choice % 2 == 0 else (j, i)
        normal = int(choice >= 2)
        precedes(a, b, normal, equality=True)
        tangent = 1 - normal
        margin = 1e-5 * min(r[i, 2 + tangent], r[j, 2 + tangent])
        for a, b in ((i, j), (j, i)):
            terms = {2 * b + tangent: 1., 2 * a + tangent: -1.}
            offset = add_dimension(terms, a, tangent, -1.)
            rows.add(terms, -margin - offset)

    center = np.zeros(size)
    center[:start] = r[:, :2].ravel()
    for k, members in enumerate(groups):
        w, h = start + 2 * k, start + 2 * k + 1
        w0, h0 = r[members[0], 2:]
        center[[w, h]] = w0, h0
        lower = .990005 * areas[members].max() / scale ** 2
        upper = 1.009995 * areas[members].min() / scale ** 2
        if lower > upper:
            return (), "shared_area"
        rows.second_order.append([({w: -1., h: -1.}, 0.), ({w: -1., h: 1.}, 0.),
                                  ({}, 2. * math.sqrt(lower))])
        ratio = math.sqrt(h0 / w0)
        rows.add({w: ratio, h: 1. / ratio}, 2. * math.sqrt(upper))

    wire_ref = reference[0] / scale
    area_ref = reference[1] / scale ** 2
    wire = {}
    far_b2b = np.where(near_b2b, 0., np.where(ordered != 0., ordered, np.sign(b2b_delta))) * weights[:, None]
    far_p2b = np.where(near_p2b, 0., np.sign(p2b_delta)) * pin_weights[:, None]
    gradient = np.zeros_like(centers)
    np.add.at(gradient, first, far_b2b / wire_ref)
    np.add.at(gradient, second, -far_b2b / wire_ref)
    np.add.at(gradient, modules, far_p2b / wire_ref)
    wire_offset = -float(np.sum(far_p2b * pins)) / wire_ref
    for i, axis in zip(*np.nonzero(gradient)):
        weight = gradient[i, axis]
        wire[2 * i + axis] = weight
        wire_offset += add_dimension(wire, i, axis, .5 * weight)
    col = wire_start

    def add_distance(terms, offset, weight):
        nonlocal col
        rows.add(terms | {col: -1.}, -offset)
        rows.add({k: -v for k, v in terms.items()} | {col: -1.}, offset)
        wire[col] = float(weight) / wire_ref
        col += 1

    for axis in (0, 1):
        near = near_b2b[:, axis]
        for i, j, weight in zip(first[near], second[near], weights[near]):
            terms = {2 * i + axis: 1., 2 * j + axis: -1.}
            offset = add_dimension(terms, i, axis, .5) + add_dimension(terms, j, axis, -.5)
            add_distance(terms, offset, weight)
        near = near_p2b[:, axis]
        for i, pin, weight in zip(modules[near], pins[near], pin_weights[near]):
            terms = {2 * i + axis: 1.}
            offset = add_dimension(terms, i, axis, .5) - pin[axis]
            add_distance(terms, offset, weight)
    rows.add(wire | {wire_excess: -1.}, 1. - wire_offset)

    low = r[:, :2].min(axis=0)
    high = (r[:, :2] + r[:, 2:]).max(axis=0)
    center[[left, right, bottom, top]] = low[0], high[0], low[1], high[1]
    width, height = high - low
    ratio = math.sqrt(height / width)
    extent = {left: -ratio, right: ratio, bottom: -1. / ratio, top: 1. / ratio}
    rows.second_order.append([({area_excess: -1.}, 2.), ({area_excess: -1.}, 0.),
                              ({k: -v / math.sqrt(area_ref) for k, v in extent.items()}, 0.)])

    movement = np.zeros(size)
    movement[:frame + 4] = 1e-6
    linear = -movement * center
    linear[wire_excess] = linear[area_excess] = 1.
    for k, weight in wire.items():
        linear[k] += .001 * weight
    for k, weight in extent.items():
        linear[k] += .001 * weight / math.sqrt(area_ref)

    program = sparse.diags(movement, format="csc"), linear, *rows.matrix(size)
    remaining = deadline - time.perf_counter()
    if remaining <= 0.:
        return (), "assembly_budget"
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 55
    settings.tol_feas = 1e-10
    settings.tol_gap_abs = settings.tol_gap_rel = 1e-9
    settings.time_limit = remaining
    result = clarabel.DefaultSolver(*program, settings).solve()
    status = str(result.status)
    if status not in ("Solved", "AlmostSolved") or result.x is None or not np.isfinite(result.x).all():
        return (), status

    x = np.asarray(result.x)
    candidate = r.copy()
    candidate[:, :2] = x[:start].reshape(n, 2)
    for group, members in enumerate(groups):
        candidate[members, 2:] = x[start + 2 * group:start + 2 * group + 2]
    candidate = emit(candidate * scale, flags, known, index < 0, layout)
    if contacts:
        tree = np.asarray([(i, j) for i, j, _ in contacts])
        return (candidate, snap_tree(candidate, flags, tree)), status
    return (candidate,), status


def refine_exact(problem, layout, neural, quality):
    started = time.perf_counter()
    deadline = started + EXACT_SECONDS_PER_BLOCK * problem.block_count
    areas, flags, known = problem.area_targets, problem.constraints, problem.target_positions
    wire_ref, area_ref = references(np.asarray(neural, dtype=np.float64), areas, flags,
                                    problem.b2b_connectivity, problem.p2b_connectivity,
                                    problem.pins_pos, CALIBRATION)
    ref = wire_ref * .98, area_ref * .995
    best = layout
    metrics = primitives(best, quality)
    statuses = []
    accepted = 0

    def proxy(values):
        wire, area, soft = values
        gap = max(0., wire / ref[0] - 1.) + max(0., area / ref[1] - 1.)
        return (1. + .5 * gap) * math.exp(2. * soft / quality.maximum)

    for attempt in range(MAX_EXACT_PASSES):
        candidates, status = _optimize(problem, best, quality, ref,
                                       alternate=bool(attempt), deadline=deadline)
        statuses.append(status)
        old_cost = proxy(metrics)
        winning = (old_cost, 1., metrics[0] / ref[0] + metrics[1] / ref[1])
        choice = None
        for candidate in candidates:
            if not valid_layout(candidate, areas, flags, known):
                continue
            values = primitives(candidate, quality)
            if values[2] > metrics[2]:
                continue
            cost = proxy(values)
            bound = quality_bound(metrics, values, quality.maximum)
            rank = (cost, bound, values[0] / ref[0] + values[1] / ref[1])
            if rank < winning and (bound <= 1. or cost < old_cost - .0005):
                choice, winning = (candidate, values), rank
        if choice is None:
            break
        best, metrics = choice
        accepted += 1
        now = time.perf_counter()
        if deadline - now < .9 * (now - started):
            break
    return best, {"seconds": time.perf_counter() - started, "statuses": statuses, "accepted": accepted}


def refine(problem, layout, neural):
    """Spend the old shape budget on a shorter A and a bounded exact pass."""
    started = time.perf_counter()
    quality = LayoutQuality(problem.area_targets, problem.constraints, problem.b2b_connectivity,
                            problem.p2b_connectivity, problem.pins_pos)
    legacy = geometry_a(problem, layout, neural, shape_budget_factor=SHAPE_SECONDS_PER_BLOCK)
    base = legacy.layout if check_layout(problem, legacy.layout).is_feasible else layout
    after_exact, exact = refine_exact(problem, base, neural, quality)
    sweep_started = time.perf_counter()
    improved = sweep(problem, after_exact, quality)
    fallback = not check_layout(problem, improved).is_feasible
    return (base if fallback else improved), {
        "geometry_seconds": time.perf_counter() - started,
        "legacy_seconds": legacy.diagnostics["seconds"],
        "legacy_modes": len(legacy.diagnostics["neighborhood"]["stages"]),
        "exact": exact,
        "sweep_seconds": time.perf_counter() - sweep_started,
        "sweep_changed": not np.array_equal(improved, after_exact),
        "fallback": fallback,
    }
