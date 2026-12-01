"""Embed ECBL walls in the reference placement for fixed-room swaps."""

from dataclasses import dataclass

import numpy as np

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import (
    ECBL, Incompatible, WallGraph,
)


OVERLAP_TOLERANCE = 1e-6


def _disjoint_guide(layout):
    """Use disjoint proxy extents for encoding, preserving the real block sizes."""
    low = layout[:, :2]
    high = low + layout[:, 2:]
    overlap = np.minimum(high[:, None], high) - np.maximum(low[:, None], low)
    first, second = np.nonzero(np.triu((overlap > 0.).all(axis=2), 1))
    if not len(first):
        return layout

    lengths = overlap[first, second]
    can_trim = (lengths <= OVERLAP_TOLERANCE) & (low[first] != low[second])
    # Trim the earlier rectangle only when its far edge participates in
    # the intersection. An interval containing the other one may need the
    # other separation axis.
    split = np.maximum(low[first], low[second])
    must_trim = np.where(low[first] < low[second], high[first], high[second]) - split
    can_trim &= must_trim <= OVERLAP_TOLERANCE
    if not can_trim.any(axis=1).all():
        raise Incompatible("no tolerance-sized, nondegenerate split for overlapping blocks")
    axis = np.where(can_trim, must_trim, np.inf).argmin(axis=1)
    earlier = np.where(low[first, axis] < low[second, axis], first, second)
    clipped = high.copy()
    np.minimum.at(clipped, (earlier, axis), split[np.arange(len(axis)), axis])

    guide = layout.copy()
    trim = clipped < high
    width = clipped[trim] - low[trim]
    # Recover an upper edge on the legal side of its split despite roundoff.
    guide[:, 2:][trim] = np.where(low[trim] + width > clipped[trim],
                                  np.nextafter(width, 0.), width)
    return guide


@dataclass(frozen=True)
class ReferenceSlots:
    lower: np.ndarray
    upper: np.ndarray

    @classmethod
    def from_layout(cls, layout):
        guide = _disjoint_guide(layout)
        topology = ECBL.from_layout(guide)
        walls = topology.walls()
        n = len(layout)
        lower = np.empty((len(walls), 2))
        upper = np.empty_like(lower)
        for axis in (0, 1):
            graph = WallGraph(walls, axis)
            values = np.zeros(graph.count)
            np.maximum.at(values, graph.near[:n], guide[:, axis])
            np.maximum.at(values, graph.far[:n], guide[:, axis] + guide[:, axis + 2])
            # Existing room edges constrain wall order. The initialized far
            # edges already include the reference dimensions and offsets.
            for wall, outgoing in graph.order:
                for dest, _ in outgoing:
                    values[dest] = max(values[dest], values[wall])
            lower[:, axis] = values[graph.near]
            upper[:, axis] = values[graph.far]

        if (lower[:n] - layout[:, :2] > OVERLAP_TOLERANCE).any() or (
            layout[:, :2] + layout[:, 2:] - upper[:n] > OVERLAP_TOLERANCE
        ).any():
            raise Incompatible("ECBL walls cannot contain the reference layout within tolerance")
        return cls(lower, upper)

    def with_perimeter(self, layout):
        """Append two false slots to the room frame for a single exchange."""
        high = (layout[:, :2] + layout[:, 2:]).max(axis=0)
        padding = layout[:, 2:].max(axis=0)
        lower = np.vstack((self.lower, (high[0], 0.), (0., high[1])))
        upper = np.vstack((self.upper, (high[0] + padding[0], high[1]), high + padding))
        return lower, upper
