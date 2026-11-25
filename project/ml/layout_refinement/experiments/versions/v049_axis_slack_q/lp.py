"""Exact one-axis HPWL and outline subproblems on realized rectangles."""

import math
import time

import numpy as np

from ..v001_lp_geometry.geometry import _Expired, _LinearProgram


LOW_BITS = (1, 8)
HIGH_BITS = (2, 4)


def _equal(program, terms, value):
    program.row(terms, value)
    program.row({key: -coef for key, coef in terms.items()}, -value)


class AxisProblem:
    def __init__(self, axis, layout, metrics, problem, scale, tree, connected):
        self.axis, self.layout, self.scale = axis, layout, scale
        self.anchored = problem.constraints[:, 1] > 0
        self.boundary = problem.constraints[:, 4]
        self.xy = layout[:, axis] / scale
        self.size = layout[:, axis + 2] / scale
        self.low = metrics.low[axis] / scale
        self.high = metrics.high[axis] / scale
        self.span = self.high - self.low
        self.good = ~metrics.boundary_misses
        other = 1 - axis
        n = len(layout)
        lo = layout[:, other]
        hi = lo + layout[:, other + 2]
        overlap = np.minimum(hi[:, None], hi) - np.maximum(lo[:, None], lo)
        first, second = np.nonzero(np.triu(overlap > 0., k=1))
        swap = self.xy[first] > self.xy[second]
        left = np.where(swap, second, first)
        right = np.where(swap, first, second)
        # Keep the incumbent feasible even for an evaluator-tolerated roundoff overlap.
        tolerance = np.maximum(0., self.xy[left] + self.size[left] - self.xy[right])
        self.edges = list(zip(left.tolist(), right.tolist(), tolerance.tolist()))
        self.relation = np.zeros((n, n), dtype=bool)
        self.relation[left, right] = True
        self.contacts, candidates = [], []
        for (i, j), touching in zip(tree, connected):
            i, j = int(i), int(j)
            a, b = (i, j) if self.xy[i] <= self.xy[j] else (j, i)
            if touching:
                if overlap[i, j] > 0.:
                    residual = self.xy[a] + self.size[a] - self.xy[b]
                    self.contacts.append((a, b, residual, True))
                else:
                    intersection = min(self.xy[a] + self.size[a], self.xy[b] + self.size[b]) - self.xy[b]
                    margin = max(0., intersection * .5)
                    self.contacts.extend(((a, b, margin, False), (b, a, margin, False)))
            elif (overlap[i, j] > 0. and not (self.anchored[i] and self.anchored[j])
                  and not (self.relation[a] & self.relation[:, b]).any()):
                gap = max(0., self.xy[b] - self.xy[a] - self.size[a])
                candidates.append((gap, a, b, "group"))
        self.tree = tree[connected]

        other_low = layout[:, other] - metrics.low[other]
        other_high = metrics.high[other] - (layout[:, other] + layout[:, other + 2])
        other_met = (((self.boundary & LOW_BITS[other]) == 0) | (other_low < 1e-6))
        other_met &= (((self.boundary & HIGH_BITS[other]) == 0) | (other_high < 1e-6))
        for i in np.flatnonzero(metrics.boundary_misses & other_met):
            code = self.boundary[i]
            if (code & LOW_BITS[axis]) and not self.relation[:, i].any():
                candidates.append((self.xy[i] - self.low, int(i), n, "low"))
            if (code & HIGH_BITS[axis]) and not self.relation[i].any():
                candidates.append((self.high - self.xy[i] - self.size[i],
                                   int(i), n + 1, "high"))
        candidates.sort(key=lambda item: item[0])
        self.repair = candidates[0] if candidates else None

        b2b = problem.b2b_connectivity
        p2b = problem.p2b_connectivity
        b2b = b2b[(b2b[:, 2] > 0) & (b2b[:, 0] != b2b[:, 1])]
        p2b = p2b[p2b[:, 2] > 0]
        total = max(float(b2b[:, 2].sum() + p2b[:, 2].sum()), 1e-12)
        self.wires = [
            (int(i), int(j), 0., weight / total)
            for i, j, weight in b2b
        ]
        self.wires.extend(
            (int(i), None, float(problem.pins_pos[int(pin), axis] / scale), weight / total)
            for pin, i, weight in p2b
        )
        centers = self.xy + .5 * self.size
        self.wire_axis = sum(weight * abs(centers[i] - (centers[j] if j is not None else pin))
                             for i, j, pin, weight in self.wires)
        self.shape_units = self._shape_units(problem)

    def _shape_units(self, problem):
        shape_groups = {}
        for i, mib in enumerate(problem.constraints[:, 2]):
            key = (int(mib), *(round(float(value), 4) for value in self.layout[i, 2:])) if mib else (0, i)
            shape_groups.setdefault(key, []).append(i)
        rigid = (problem.constraints[:, :2] > 0).any(axis=1)
        area_over_other_side = problem.area_targets / self.layout[:, 3 - self.axis] / self.scale
        units = []
        for members in shape_groups.values():
            if rigid[members].any():
                continue
            lower = float(.990001 * area_over_other_side[members].max())
            upper = float(1.009999 * area_over_other_side[members].min())
            if upper - lower > 1e-9:
                units.append((members, lower, upper))
        return units

    def slack(self, wire_targets, weights, wire_reference):
        left = np.full(len(self.xy), self.low)
        right = self.high - self.size
        for i, j, tolerance in self.edges:
            upper = tolerance - self.size[i]
            left[j] = max(left[j], self.xy[i] - upper)
            right[i] = min(right[i], self.xy[j] + upper)
        left[self.anchored] = self.xy[self.anchored]
        right[self.anchored] = self.xy[self.anchored]
        destination = wire_targets[:, self.axis] / self.scale - .5 * self.size
        movement = np.clip(destination, left, np.maximum(left, right)) - self.xy
        return (float(np.maximum(right - left, 0).mean() / self.span),
                float((abs(movement) * weights).sum() * self.scale / wire_reference))

    def solve(self, goal, soft_maximum, deadline, diagnostics):
        n = len(self.xy)
        program = _LinearProgram()
        for i, value in enumerate(self.xy):
            program.variable(bounds=(value, value) if self.anchored[i] else (0., None))
        prioritize_area = goal == "area"
        # A small second objective resolves equal-span area solutions.
        frame_weight = (1. if prioritize_area else 1e-5) / self.span
        low = program.variable(-frame_weight)
        high = program.variable(frame_weight)
        widths = {}
        for members, lower, upper in self.shape_units:
            column = program.variable(bounds=(lower, upper))
            widths.update((member, column) for member in members)

        def extent(terms, block, coefficient=1.):
            column = widths.get(block)
            if column is None:
                return coefficient * self.size[block]
            terms[column] = terms.get(column, 0.) + coefficient
            return 0.

        for i in range(n):
            program.row({low: 1., i: -1.}, 0.)
            terms = {i: 1., high: -1.}
            constant = extent(terms, i)
            program.row(terms, -constant)
            if self.good[i]:
                if self.boundary[i] & LOW_BITS[self.axis]:
                    _equal(program, {i: 1., low: -1.}, 0.)
                if self.boundary[i] & HIGH_BITS[self.axis]:
                    _equal(program, terms, -constant)
        allow = min(1.08, math.exp(2. / soft_maximum)) if goal == "repair" else 1.
        program.row({high: 1., low: -1.}, self.span * allow)
        for i, j, tolerance in self.edges:
            terms = {i: 1., j: -1.}
            constant = extent(terms, i)
            program.row(terms, tolerance - constant)
        for i, j, value, equality in self.contacts:
            if equality:
                terms = {i: 1., j: -1.}
                constant = extent(terms, i)
                _equal(program, terms, value - constant)
            else:
                terms = {j: 1., i: -1.}
                constant = extent(terms, i, -1.)
                program.row(terms, -value - constant)
        extra_contact = None
        if goal == "repair":
            _, i, j, kind = self.repair
            terms = {i: 1., j: -1.}
            constant = 0. if kind == "low" else extent(terms, i)
            _equal(program, terms, -constant)
            if kind == "group":
                extra_contact = (i, j)

        wire_terms = {}
        wire_weight = (1e-5 if prioritize_area else 1.) / max(self.wire_axis, 1e-8)
        for i, j, pin, weight in self.wires:
            term = program.variable(weight * wire_weight)
            difference = {i: 1.}
            constant = extent(difference, i, .5)
            if j is not None:
                difference[j] = -1.
                constant += extent(difference, j, -.5)
            else:
                constant -= pin
            program.row({**difference, term: -1.}, -constant)
            program.row({**{k: -v for k, v in difference.items()}, term: -1.}, constant)
            wire_terms[term] = weight
        program.row(wire_terms, self.wire_axis * allow)
        try:
            result = program.solve(deadline, diagnostics)
        except _Expired:
            return None, self.tree, "deadline"
        if not result.success:
            return None, self.tree, str(result.status)
        layout = self.layout.copy()
        layout[:, self.axis] = np.maximum(0., result.x[:n] * self.scale)
        for i, column in widths.items():
            layout[i, self.axis + 2] = result.x[column] * self.scale
        layout[self.anchored] = self.layout[self.anchored]
        tree = self.tree if extra_contact is None else np.vstack((self.tree, extra_contact))
        return layout, tree, "ok"
