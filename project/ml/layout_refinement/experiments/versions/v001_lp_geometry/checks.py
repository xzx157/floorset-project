"""Actual block geometry checks and input-only official soft statistics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import ProblemInput, array_copy
from .topology import validate_topology


@dataclass(frozen=True)
class HardCheck:
    is_feasible: bool
    overlap_violations: int = 0
    area_violations: int = 0
    dimension_violations: int = 0
    topology_violations: int = 0
    reason: str = ""


@dataclass(frozen=True)
class SoftViolations:
    boundary_violations: int
    grouping_violations: int
    mib_violations: int
    total_soft_violations: int
    max_possible_violations: int
    violations_relative: float


def check_layout(problem: ProblemInput, layout, topology=None):
    r = array_copy(layout)
    n = problem.block_count
    if r.shape != (n, 4) or not np.isfinite(r).all():
        return HardCheck(False, reason="invalid_shape_or_nonfinite")
    if (r[:, :2] < 0).any() or (r[:, 2:] <= 0).any():
        return HardCheck(False, reason="negative_coordinate_or_nonpositive_size")
    overlap = np.minimum(r[:, None, :2] + r[:, None, 2:], r[None, :, :2] + r[None, :, 2:])
    overlap -= np.maximum(r[:, None, :2], r[None, :, :2])
    overlaps = int(np.triu((overlap > 1e-6).all(axis=2), 1).sum())
    rigid = (problem.constraints[:, :2] != 0).any(axis=1)
    anchored = problem.constraints[:, 1] != 0
    area_count = int((abs(r[~rigid, 2:].prod(axis=1) / problem.area_targets[~rigid] - 1) > .01).sum())
    bad_dimensions = (abs(r[:, 2:] - problem.target_positions[:, 2:]) > 1e-4).any(axis=1) & rigid
    bad_dimensions |= (abs(r[:, :2] - problem.target_positions[:, :2]) > 1e-4).any(axis=1) & anchored
    dimension_count = int(bad_dimensions.sum())
    topology_count = 0
    if topology is not None:
        try:
            t, _ = validate_topology(topology, n)
        except ValueError:
            return HardCheck(False, overlaps, area_count, dimension_count, reason="invalid_topology")
        for axis, edges in enumerate((t.x_edges, t.y_edges)):
            for i, j in edges:
                if not (0 <= i < n and 0 <= j < n) or r[i, axis] + r[i, axis + 2] > r[j, axis] + 1e-6:
                    topology_count += 1
    feasible = not (overlaps or area_count or dimension_count or topology_count)
    return HardCheck(feasible, overlaps, area_count, dimension_count, topology_count,
                     "" if feasible else "hard_constraint_violation")


def group_components(rectangles):
    n = len(rectangles)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            overlap = np.minimum(rectangles[i, :2] + rectangles[i, 2:],
                                 rectangles[j, :2] + rectangles[j, 2:])
            overlap -= np.maximum(rectangles[i, :2], rectangles[j, :2])
            if (overlap >= 0).all() and (overlap > 0).any():
                parent[root(i)] = root(j)
    return len({root(i) for i in range(n)})


def evaluate_soft_constraints(problem: ProblemInput, layout):
    r = array_copy(layout)
    if r.shape != (problem.block_count, 4) or not np.isfinite(r).all() or (r[:, 2:] <= 0).any():
        raise ValueError("Expected finite positive-sized block layout [N,4]")
    if len(r) == 0:
        return SoftViolations(0, 0, 0, 0, 0, 0.0)
    flags = problem.constraints
    low = r[:, :2].min(axis=0)
    high = (r[:, :2] + r[:, 2:]).max(axis=0)
    boundary = 0
    for i, code in enumerate(flags[:, 4]):
        distances = (r[i, 0] - low[0], r[i, 0] + r[i, 2] - high[0],
                     r[i, 1] + r[i, 3] - high[1], r[i, 1] - low[1])
        if any(code & bit and abs(distance) >= 1e-6 for bit, distance in zip((1, 2, 4, 8), distances)):
            boundary += 1
    grouping = mib = 0
    maximum = int((flags[:, 4] != 0).sum())
    for column in (2, 3):
        for group in np.unique(flags[:, column]):
            if group <= 0:
                continue
            members = np.flatnonzero(flags[:, column] == group)
            maximum += len(members) - 1
            if column == 2:
                shapes = {(round(float(r[i, 2]), 4), round(float(r[i, 3]), 4)) for i in members}
                mib += len(shapes) - 1
            else:
                grouping += group_components(r[members]) - 1
    total = boundary + grouping + mib
    return SoftViolations(boundary, grouping, mib, total, maximum, total / max(1, maximum))
