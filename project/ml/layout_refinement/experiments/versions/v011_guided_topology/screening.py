"""Exact input objective on reference-size raw layouts, without any LP."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class Snapshot:
    cost: float
    features: np.ndarray
    boundary_misses: np.ndarray


class FastScreen:
    def __init__(self, objective, sizes):
        self.objective = objective
        self.problem = objective.problem
        self.sizes = sizes.copy()
        flags = self.problem.constraints
        self.boundary = (flags[:, 4, None] & np.array([1, 2, 4, 8])) != 0
        self.boundary_count = int(self.boundary.any(axis=1).sum())
        groups = flags[:, 3]
        active = groups[groups > 0]
        self.group_maximum = len(active) - len(np.unique(active))
        pairs = (groups[:, None] == groups) & (groups[:, None] > 0)
        self.left, self.right = np.nonzero(np.triu(pairs, k=1))
        self.mib = 0
        mib_maximum = 0
        for group in np.unique(flags[:, 2]):
            if group > 0:
                members = np.flatnonzero(flags[:, 2] == group)
                mib_maximum += len(members) - 1
                self.mib += len({(round(float(w), 4), round(float(h), 4))
                                 for w, h in sizes[members]}) - 1
        self.denominator = max(1, self.boundary_count + self.group_maximum + mib_maximum)
        b2b, p2b = self.problem.b2b_connectivity, self.problem.p2b_connectivity
        self.wire_a, self.wire_b = b2b[:, :2].astype(int).T
        self.wire_weights = b2b[:, 2]
        self.pin_ids, self.pin_blocks = p2b[:, :2].astype(int).T
        self.pin_weights = p2b[:, 2]

    def measure(self, layout, active_rooms, phase=0.):
        if not np.array_equal(layout[:, 2:], self.sizes):
            raise ValueError("fast topology scoring requires fixed reference sizes")
        n = len(layout)
        xy, far = layout[:, :2], layout[:, :2] + layout[:, 2:]
        low, high = xy.min(axis=0), far.max(axis=0)
        distances = np.column_stack((xy[:, 0] - low[0], far[:, 0] - high[0],
                                     far[:, 1] - high[1], xy[:, 1] - low[1]))
        misses = (self.boundary & (np.abs(distances) >= 1e-6)).any(axis=1)
        boundary = int(misses.sum())
        overlap = np.minimum(far[self.left], far[self.right]) - np.maximum(xy[self.left], xy[self.right])
        touching = (overlap >= 0).all(axis=1) & (overlap > 0).any(axis=1)
        grouping = self.group_maximum
        if touching.any():
            rows, cols = self.left[touching], self.right[touching]
            contacts = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
            grouping -= n - connected_components(contacts, directed=False, return_labels=False)
        centers = xy + layout[:, 2:] / 2
        wire = float((np.abs(centers[self.wire_a] - centers[self.wire_b]).sum(axis=1)
                      * self.wire_weights).sum()
                     + (np.abs(self.problem.pins_pos[self.pin_ids] - centers[self.pin_blocks]).sum(axis=1)
                        * self.pin_weights).sum())
        extent = (high - low) / self.objective.scale
        area = float(np.prod(high - low))
        relative = (boundary + grouping + self.mib) / self.denominator
        cost = (1 + .5 * (wire / self.objective.wire_reference + area / self.objective.area_reference))
        cost *= math.exp(2 * relative)
        features = np.array([
            np.log1p(n) / 5, *np.log1p(extent), np.log1p(extent.prod()),
            np.log1p(wire / self.objective.wire_reference), boundary / max(1, self.boundary_count),
            self.problem.constraints[:, 1].mean(), active_rooms / n - 1, phase,
            boundary / self.denominator, grouping / self.denominator, self.mib / self.denominator, relative,
        ])
        if not math.isfinite(cost) or not np.isfinite(features).all():
            raise ValueError("nonfinite topology screening score")
        features.setflags(write=False)
        misses.setflags(write=False)
        return Snapshot(float(cost), features, misses)
