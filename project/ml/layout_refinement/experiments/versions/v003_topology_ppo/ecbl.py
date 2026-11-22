"""ECBL with zero-size false blocks, corner insertion and anchored compaction."""

from dataclasses import dataclass
from collections import deque

import numpy as np

from ..v002_fixed_rooms.rooms import FixedRooms, ROOM_TOLERANCE
from ..v001_lp_geometry.contracts import matrix


class Incompatible(ValueError):
    """This corner list or these reference dimensions cannot realize the move."""


def _partition(layout):
    """Integer-coordinate tiling. Real rooms keep their block IDs; gaps get new IDs."""
    n = len(layout)
    ranks = []
    for axis in (0, 1):
        values = np.r_[0., layout[:, axis], layout[:, axis] + layout[:, 2 + axis]]
        unique, inverse = np.unique(values, return_inverse=True)
        tolerance = min(1e-6, float(layout[:, axis + 2].min()) / 4)
        rank = 0
        start = unique[0]
        levels = []
        for value in unique:
            if value - start > tolerance:
                rank += 1
                start = value
            levels.append(rank)
        ranks.append(np.asarray(levels)[inverse])
    x, y = ranks
    rooms = np.column_stack((x[1:n+1], y[1:n+1], x[n+1:], y[n+1:])).tolist()
    cells = np.zeros((y.max(), x.max()), dtype=bool)
    for left, bottom, right, top in rooms:
        if left >= right or bottom >= top or cells[bottom:top, left:right].any():
            raise Incompatible("initial rectangles have no disjoint coordinate partition")
        cells[bottom:top, left:right] = True
    previous = {}
    for row, occupied in enumerate(cells):
        endpoints = np.flatnonzero(np.diff(np.r_[False, ~occupied, False]))
        current = {}
        for left, right in endpoints.reshape(-1, 2):
            span = int(left), int(right)
            index = previous.get(span)
            if index is None:
                index = len(rooms)
                rooms.append([left, row, right, row + 1])
            else:
                rooms[index][3] = row + 1
            current[span] = index
        previous = current
    return np.asarray(rooms, dtype=int)


@dataclass(frozen=True)
class ECBL:
    order: tuple
    direction: tuple   # 0 inserts from the right, 1 from the top
    cover: tuple       # number of old boundary rooms covered; first entry is zero
    block_count: int

    @classmethod
    def from_layout(cls, layout, extend_factor=2.0):
        layout = matrix(layout, 4, "ECBL initial rectangles")
        if (layout[:, :2] < 0).any() or (layout[:, 2:] <= 0).any():
            raise ValueError("expected nonnegative coordinates and positive real block sizes")
        if not np.isfinite(extend_factor) or extend_factor < 1:
            raise ValueError("ECBL extension factor must be finite and at least one")
        if not len(layout):
            return cls((), (), (), 0)
        rectangles = _partition(layout)
        corner = rectangles[:, 2:].max(axis=0)
        active = np.ones(len(rectangles), dtype=bool)
        records = []
        for _ in range(len(rectangles) - 1):
            corners = np.flatnonzero(active & (rectangles[:, 2:] == corner).all(axis=1))
            if len(corners) != 1:
                raise Incompatible("ambiguous northeast corner")
            index = int(corners[0])
            rect = rectangles[index]
            for axis in (0, 1):
                cross = 1 - axis
                neighbors = active & (rectangles[:, axis+2] == rect[axis])
                neighbors &= rectangles[:, cross+2] > rect[cross]
                neighbors &= rectangles[:, cross] < rect[cross+2]
                adjacent = rectangles[neighbors]
                if (len(adjacent) and adjacent[:, cross].min() == rect[cross]
                        and adjacent[:, cross+2].max() == rect[cross+2]):
                    rectangles[neighbors, axis+2] = corner[axis]
                    active[index] = False
                    records.append((index, axis, len(adjacent)))
                    break
            else:
                raise Incompatible("corner has no deletable side")
        records.append((int(np.flatnonzero(active)[0]), 0, 0))
        order, direction, cover = map(list, zip(*reversed(records)))
        n = len(layout)
        for i in range(len(order), int(np.floor(extend_factor * n))):
            order.append(i)
            direction.append(0)
            cover.append(1)
        return cls(cls._number_false(order, n), tuple(direction), tuple(cover), n)

    @staticmethod
    def _number_false(order, n):
        ids = iter(range(n, n + len(order)))
        return tuple(next(ids) if room >= n else room for room in order)

    @property
    def active_count(self):
        return next((i for i in range(len(self.order), 0, -1)
                     if self.order[i-1] < self.block_count), 0)

    def to_lists(self):
        s = tuple(room if room < self.block_count else "FB" for room in self.order)
        l = "".join(str(1 - d) for d in self.direction[1:])
        t = "".join("1" * (count - 1) + "0" for count in self.cover[1:])
        return s, l, t

    @classmethod
    def from_lists(cls, s, l, t):
        real = [r for r in s if r != "FB"]
        n = len(real)
        if (any(isinstance(r, bool) or not isinstance(r, (int, np.integer)) for r in real)
                or sorted(real) != list(range(n)) or (len(s) and not n)):
            raise ValueError("ECBL S must contain every real ID exactly once and optional FBs")
        length = max(0, len(s)-1)
        if (not isinstance(l, str) or not isinstance(t, str) or len(l) != length
                or set(l+t) - {"0", "1"} or t.count("0") != length or (t and t[-1] != "0")):
            raise ValueError("invalid ECBL orientation or unary T runs")
        if not n:
            return cls((), (), (), 0)
        order = cls._number_false([n if r == "FB" else r for r in s], n)
        result = cls(order, (0,) + tuple(1-int(bit) for bit in l),
                     (0,) + tuple(len(run)+1 for run in t.split("0")[:-1]), n)
        result.walls()
        return result

    def walls(self):
        """Return west/south/east/north wall IDs indexed by room ID."""
        n = self.active_count
        bounds = np.zeros((n, 4), dtype=int)
        if n == 0:
            return bounds
        first = self.order[0]
        bounds[first] = (0, 0, 1, 1)
        fronts = [[first], [first]]
        for position in range(1, n):
            room, axis, count = self.order[position], self.direction[position], self.cover[position]
            side = fronts[axis]
            if not 1 <= count <= len(side):
                raise Incompatible("corner insertion exceeds the available frontier")
            covered = side[-count:]
            wall = position + 1
            cross = 1 - axis
            bounds[room] = (0, 0, 1, 1)
            bounds[room, axis] = wall
            bounds[room, cross] = bounds[covered[0], cross]
            bounds[covered, axis+2] = wall
            side[-count:] = [room]
            fronts[cross].append(room)
        return bounds

    def edits(self, problem):
        movable = []
        result = []
        active = self.active_count
        for i, room in enumerate(self.order[:active]):
            if room < problem.block_count and problem.constraints[room, 1]:
                continue
            if room < problem.block_count:
                movable.append(i)
                for j in (i-1, i+1):
                    if 0 <= j < len(self.order) and self.order[j] >= self.block_count:
                        result.append(("swap_fb", i, j))
            if i:
                result.extend([("turn", i, i), ("grow", i, i)])
                if self.cover[i] > 1:
                    result.append(("shrink", i, i))
        result.extend(("swap", i, j) for i, j in zip(movable, movable[1:]))
        return result

    def edited(self, action):
        kind, i, j = action
        order, direction, cover = list(self.order), list(self.direction), list(self.cover)
        if kind in ("swap", "swap_fb"):
            order[i], order[j] = order[j], order[i]
            if kind == "swap_fb":
                order = self._number_false(order, self.block_count)
        elif kind == "turn":
            direction[i] = 1 - direction[i]
        else:
            cover[i] += 1 if kind == "grow" else -1
        return ECBL(tuple(order), tuple(direction), tuple(cover), self.block_count)


class WallGraph:
    def __init__(self, bounds, axis):
        self.near = bounds[:, axis]
        self.far = bounds[:, axis+2]
        count = int(max(self.far.max(initial=1), self.near.max(initial=0))) + 1
        outgoing = [[] for _ in range(count)]
        indegree = np.zeros(count, dtype=int)
        for room, (a, b) in enumerate(zip(self.near, self.far)):
            outgoing[a].append((b, room))
            indegree[b] += 1
        ready = deque(np.flatnonzero(indegree == 0))
        self.order = []
        while ready:
            wall = ready.popleft()
            if outgoing[wall]:
                self.order.append((wall, outgoing[wall]))
            for dest, _ in outgoing[wall]:
                indegree[dest] -= 1
                if not indegree[dest]:
                    ready.append(dest)
        if indegree.any():
            raise Incompatible("cyclic wall constraints")
        self.count = count

    def coordinates(self, lengths, anchors, positions):
        values = np.zeros(self.count)
        np.maximum.at(values, self.far[anchors], positions + lengths[anchors])
        for wall, targets in self.order:
            for dest, room in targets:
                values[dest] = max(values[dest], values[wall] + lengths[room])
        if (values[self.near[anchors]] > positions + ROOM_TOLERANCE).any():
            raise Incompatible("reference geometry would displace a preplaced block")
        return values[self.near], values[self.far]


class Decoder:
    def __init__(self, topology, problem):
        bounds = topology.walls()
        self.axes = [WallGraph(bounds, axis) for axis in (0, 1)]
        self.room_count = len(bounds)
        self.anchors = np.flatnonzero(problem.constraints[:, 1])
        self.known = problem.target_positions[self.anchors]

    def decode(self, sizes, reference_xy):
        n = len(sizes)
        lengths = np.zeros((self.room_count, 2))
        lengths[:n] = sizes
        rooms = np.empty((self.room_count, 4))
        for axis, graph in enumerate(self.axes):
            low, high = graph.coordinates(lengths[:, axis], self.anchors, self.known[:, axis])
            rooms[:, axis] = low
            rooms[:, axis+2] = high - low
        lower = rooms[:n, :2]
        upper = lower + rooms[:n, 2:] - sizes
        raw = np.c_[np.maximum(lower, np.minimum(upper, reference_xy)), sizes]
        raw[self.anchors] = self.known
        return rooms, raw

    def fixed_rooms(self, sizes, reference_xy):
        rooms, raw = self.decode(sizes, reference_xy)
        return FixedRooms(rooms, np.arange(len(sizes)), sizes), raw
