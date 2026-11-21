"""Vectorized geometry kernels; no reference layouts or labels are consumed."""

import math
import numpy as np


def group_components(rectangles):
    """Exact rectangle-union polygon components, excluding point-only contacts."""
    n = len(rectangles)
    if n < 2:
        return n
    overlap = np.minimum(rectangles[:, None, :2]+rectangles[:, None, 2:],
                         rectangles[None, :, :2]+rectangles[None, :, 2:]) - np.maximum(
                             rectangles[:, None, :2], rectangles[None, :, :2])
    adjacent = (overlap >= 0).all(-1) & (overlap > 0).any(-1)
    remaining = set(range(n))
    count = 0
    while remaining:
        reached = {remaining.pop()}
        pending = list(reached)
        for i in pending:
            neighbors = remaining.intersection(np.flatnonzero(adjacent[i]))
            remaining.difference_update(neighbors)
            pending.extend(neighbors)
        count += 1
    return count


class LayoutQuality:
    """Precompute immutable edges and groups once for repeated candidate scoring."""
    def __init__(self, areas, flags, b2b, p2b, pins, wire_reference=1.):
        self.area = areas.sum()
        self.wire_reference = wire_reference
        n = len(areas)
        edges = b2b[(b2b[:, :2] >= 0).all(-1) & (b2b[:, :2] < n).all(-1) & (b2b[:, 2] > 0)]
        self.first, self.second = edges[:, 0].astype(int), edges[:, 1].astype(int)
        self.weights = edges[:, 2]
        edges = p2b[(p2b[:, 0] >= 0) & (p2b[:, 0] < len(pins)) & (p2b[:, 1] >= 0) & (p2b[:, 1] < n) & (p2b[:, 2] > 0)]
        self.pin_modules = edges[:, 1].astype(int)
        self.pin_coordinates = pins[edges[:, 0].astype(int)]
        self.pin_weights = edges[:, 2]
        self.boundary = flags[:, 4].astype(int)
        self.boundary_mask = (self.boundary[:, None] & np.array([1, 2, 4, 8])) != 0
        self.groups = {column: [np.flatnonzero(flags[:, column] == group)
                               for group in np.unique(flags[:, column]) if group > 0]
                       for column in (2, 3)}
        self.maximum = max(1, (self.boundary > 0).sum() + sum(
            max(0, len(members)-1) for groups in self.groups.values() for members in groups))

    def wire(self, rectangles):
        centers = rectangles[:, :2]+rectangles[:, 2:]/2
        return float(np.sum(np.abs(centers[self.first]-centers[self.second]).sum(-1)*self.weights) +
                     np.sum(np.abs(self.pin_coordinates-centers[self.pin_modules]).sum(-1)*self.pin_weights))

    def evaluate(self, rectangles):
        wire = self.wire(rectangles)
        low = rectangles[:, :2].min(0)
        high = (rectangles[:, :2]+rectangles[:, 2:]).max(0)
        distances = np.column_stack((abs(rectangles[:, 0]-low[0]),
                                     abs(rectangles[:, 0]+rectangles[:, 2]-high[0]),
                                     abs(rectangles[:, 1]+rectangles[:, 3]-high[1]),
                                     abs(rectangles[:, 1]-low[1])))
        violations = int(((distances >= 1e-6) & self.boundary_mask).any(-1).sum())
        for members in self.groups[2]:
            violations += len({tuple(shape) for shape in np.round(rectangles[members, 2:], 4)})-1
        for members in self.groups[3]:
            violations += max(0, group_components(rectangles[members])-1)
        score = (1+0.5*(max(0, wire/max(self.wire_reference, 1e-8)-1) +
                        max(0, np.prod(high-low)/self.area-1))) * math.exp(2*violations/self.maximum)
        return float(score), wire

    def __call__(self, rectangles):
        return self.evaluate(rectangles)[0]


def greedy(rectangles, flags):
    """Scan the same free intervals, score placement candidates in array batches."""
    placed = {i: tuple(rectangles[i]) for i in range(len(rectangles)) if flags[i, 1] > 0}
    remaining = set(range(len(rectangles))) - placed.keys()
    while remaining:
        counts = {}
        for j in placed:
            group = flags[j, 3]
            if group > 0:
                counts[group] = counts.get(group, 0)+1
        i = max(remaining, key=lambda k: (counts.get(flags[k, 3], 0), flags[k, 4] > 0,
                                           rectangles[k, 2]*rectangles[k, 3], -k))
        px, py, width, height = rectangles[i]
        px=max(px,0.);py=max(py,0.)
        previous = np.array(list(placed.values())).reshape(-1, 4)
        rows = {py, 0.}
        for ox, oy, ow, oh in previous:
            rows.update((oy, oy+oh, oy-height, oy+oh-height))
        proposals = []
        for y in sorted((y for y in rows if y >= 0), key=lambda value: (abs(value-py), value))[:40]:
            intersects = (y < previous[:, 1]+previous[:, 3]-1e-10) & (previous[:, 1] < y+height-1e-10)
            blocked = previous[intersects]
            if len(blocked):
                left = blocked[:, 0]
                right = left+blocked[:, 2]
                order = np.lexsort((right, left))
                left, right = left[order], right[order]
                initial = 0.
                running = np.maximum(initial, np.maximum.accumulate(right))
                before = np.r_[initial, running[:-1]]
                gaps = left-before >= width
                xs = np.maximum(before[gaps], np.minimum(px, left[gaps]-width))
                xs = np.r_[xs, max(running[-1], px)]
            else:
                xs = np.array([px])
            proposals.extend((x, y) for x in xs)
        positions = np.asarray(proposals)
        adjacent = np.zeros(len(positions))
        if flags[i, 3] > 0:
            mates = np.array([r for j, r in placed.items() if flags[j, 3] == flags[i, 3]]).reshape(-1, 4)
            if len(mates):
                x, y = positions[:, 0, None], positions[:, 1, None]
                horizontal = ((abs(x+width-mates[:, 0]) < 1e-7) | (abs(x-mates[:, 0]-mates[:, 2]) < 1e-7))
                horizontal &= np.minimum(y+height, mates[:, 1]+mates[:, 3])-np.maximum(y, mates[:, 1]) > 1e-7
                vertical = ((abs(y+height-mates[:, 1]) < 1e-7) | (abs(y-mates[:, 1]-mates[:, 3]) < 1e-7))
                vertical &= np.minimum(x+width, mates[:, 0]+mates[:, 2])-np.maximum(x, mates[:, 0]) > 1e-7
                adjacent = (horizontal | vertical).sum(-1)
        costs = np.hypot(positions[:, 0]-px, positions[:, 1]-py)-0.2*adjacent
        chosen = np.lexsort((positions[:, 1], positions[:, 0], costs))[0]
        placed[i] = (*positions[chosen], width, height)
        remaining.remove(i)
    return np.array([placed[i] for i in range(len(rectangles))])


def separation_pairs(rectangles, flags, directions, alternative, boundary_strict, role_topology,
                     allow_invalid=False, bias=0.03, bias_on_all=False):
    """Choose all pairwise directions in one vectorized batch."""
    n = len(rectangles)
    i, j = np.triu_indices(n, 1)
    keep = ~((flags[i, 1] > 0) & (flags[j, 1] > 0))
    i, j = i[keep], j[keep]
    a, b = rectangles[i], rectangles[j]
    gaps = np.column_stack((b[:, 0]-a[:, 0]-a[:, 2], a[:, 0]-b[:, 0]-b[:, 2],
                            b[:, 1]-a[:, 1]-a[:, 3], a[:, 1]-b[:, 1]-b[:, 3]))
    scores = gaps.copy()
    if not alternative:
        logits = directions[i, j]
        scores += np.where((np.ones(len(gaps), dtype=bool) if bias_on_all else gaps.max(-1) < 0)[:, None],
                           bias*(logits-logits.max(-1)[:, None]), 0.)
    if boundary_strict:
        first, second = flags[i, 4].astype(int), flags[j, 4].astype(int)
        forbidden = np.column_stack(((first & 2) | (second & 1), (first & 1) | (second & 2),
                                     (first & 4) | (second & 8), (first & 8) | (second & 4))).astype(bool)
        scores[forbidden] = -np.inf
        invalid = ~np.isfinite(scores).any(-1)
        if invalid.any() and not allow_invalid:
            return None
        if role_topology:
            first_roles = np.column_stack(((first & 2 > 0).astype(int)-(first & 1 > 0),
                                            (first & 4 > 0).astype(int)-(first & 8 > 0)))
            second_roles = np.column_stack(((second & 2 > 0).astype(int)-(second & 1 > 0),
                                             (second & 4 > 0).astype(int)-(second & 8 > 0)))
            mask = np.column_stack((first_roles[:, 0] < second_roles[:, 0], first_roles[:, 0] > second_roles[:, 0],
                                    first_roles[:, 1] < second_roles[:, 1], first_roles[:, 1] > second_roles[:, 1]))
            differing = mask.any(-1)
            chosen_scores = np.where(mask | ~differing[:, None], scores, -np.inf)
            choice = chosen_scores.argmax(-1)
            # Python max retains the first role choice even when all are -inf.
            failed = differing & ~np.isfinite(chosen_scores).any(-1)
            choice[failed] = mask[failed].argmax(-1)
        else:
            choice = scores.argmax(-1)
    else:
        choice = scores.argmax(-1)
    if boundary_strict and allow_invalid:
        choice[invalid] = -1
    return i, j, choice
