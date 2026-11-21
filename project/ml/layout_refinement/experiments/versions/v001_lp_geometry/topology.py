"""Validated separation DAGs, including transitive nonoverlap coverage."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from collections.abc import Mapping

import numpy as np

from .contracts import array_copy


@dataclass(frozen=True)
class SeparationTopology:
    x_edges: tuple[tuple[int, int], ...] = ()
    y_edges: tuple[tuple[int, int], ...] = ()
    encoding: str = "separation_dag/v1"

    def __post_init__(self):
        if self.encoding != "separation_dag/v1":
            raise ValueError("Unsupported topology encoding")
        for name in ("x_edges", "y_edges"):
            normalized = []
            for edge in getattr(self, name):
                if len(edge) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in edge):
                    raise ValueError("Topology edges must contain two integer IDs")
                normalized.append(tuple(map(int, edge)))
            if len(set(normalized)) != len(normalized):
                raise ValueError("Duplicate topology edge")
            object.__setattr__(self, name, tuple(sorted(normalized)))

    def as_dict(self):
        return {"encoding": self.encoding, "x_edges": [list(e) for e in self.x_edges],
                "y_edges": [list(e) for e in self.y_edges]}


def as_topology(value):
    if isinstance(value, SeparationTopology):
        return value
    if not isinstance(value, Mapping) or value.get("encoding") != "separation_dag/v1":
        raise ValueError("Expected separation_dag/v1 topology")
    if set(value) != {"encoding", "x_edges", "y_edges"}:
        raise ValueError("Topology requires exactly encoding, x_edges, y_edges")
    return SeparationTopology(value["x_edges"], value["y_edges"])


def _dag(n, edges):
    children = [[] for _ in range(n)]
    degree = [0] * n
    for i, j in edges:
        if i == j or not (0 <= i < n and 0 <= j < n):
            raise ValueError("Self-loop or invalid topology ID")
        children[i].append(j)
        degree[j] += 1
    queue = [i for i, value in enumerate(degree) if value == 0]
    heapq.heapify(queue)
    order = []
    while queue:
        i = heapq.heappop(queue)
        order.append(i)
        for j in children[i]:
            degree[j] -= 1
            if degree[j] == 0:
                heapq.heappush(queue, j)
    if len(order) != n:
        raise ValueError("Cyclic separation DAG")
    reachable = [0] * n
    for i in reversed(order):
        for j in children[i]:
            reachable[i] |= (1 << j) | reachable[j]
    return order, children, reachable


def validate_topology(topology, n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("Topology block count must be a nonnegative integer")
    topology = as_topology(topology)
    reach = tuple(_dag(n, edges)[2] for edges in (topology.x_edges, topology.y_edges))
    for i in range(n):
        for j in range(i + 1, n):
            if not any((r[i] >> j) & 1 or (r[j] >> i) & 1 for r in reach):
                raise ValueError(f"Topology does not separate pair {i},{j}")
    return topology, reach


def _reduce(n, edges):
    order, children, reachable = _dag(n, edges)
    rank = {i: k for k, i in enumerate(order)}
    keep = []
    for i in order:
        covered = 0
        for j in sorted(children[i], key=rank.__getitem__):
            if not ((covered >> j) & 1):
                keep.append((i, j))
                covered |= (1 << j) | reachable[j]
    return tuple(sorted(keep))


def extract_topology(layout, tolerance=1e-6):
    """Choose left/right/below/above in that order, then reduce each DAG."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Topology tolerance must be finite and nonnegative")
    r = array_copy(layout)
    if r.size == 0:
        r = r.reshape(0, 4)
    if r.ndim != 2 or r.shape[1] != 4 or not np.isfinite(r).all() or (r[:, 2:] <= 0).any():
        raise ValueError("Expected finite positive-sized rectangles [N,4]")
    edges = [[], []]
    for i in range(len(r)):
        for j in range(i + 1, len(r)):
            choices = ((0, i, j), (0, j, i), (1, i, j), (1, j, i))
            for axis, a, b in choices:
                if r[a, axis] + r[a, axis + 2] <= r[b, axis] + tolerance:
                    edges[axis].append((a, b))
                    break
            else:
                raise ValueError(f"Overlapping pair {i},{j}")
    topology = SeparationTopology(*(_reduce(len(r), e) for e in edges))
    return validate_topology(topology, len(r))[0]
