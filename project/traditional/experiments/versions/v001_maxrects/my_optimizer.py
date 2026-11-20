"""CPU-only MaxRects Best Short Side Fit adapted to FloorSet.

Method: Jukka Jylanki, RectangleBinPack/MaxRectsBinPack.cpp (Public Domain),
https://github.com/juj/RectangleBinPack . See DESIGN.md for pinned provenance.
This is a new Python implementation, not the official B*-tree/SA baseline.
FloorSet additions: immutable preplacements/dimensions, multiple bin sizes,
input-only wirelength tie breaks and candidate selection, safe shelf fallback.
"""

import math

from iccad2026_evaluate import FloorplanOptimizer


def _rows(value):
    if value is None:
        return []
    return value.tolist() if hasattr(value, "tolist") else list(value)


def _subtract(free, used):
    """Split ALL intersected free rectangles, then remove contained ones.

    MaxRects free rectangles can overlap each other. Subtracting from just the
    selected rectangle would leave occupied space available for a later block.
    """
    ux, uy, uw, uh = used
    pieces = []
    for x, y, w, h in free:
        if ux >= x + w or ux + uw <= x or uy >= y + h or uy + uh <= y:
            pieces.append((x, y, w, h))
            continue
        if x < ux < x + w:
            pieces.append((x, y, ux - x, h))
        if x < ux + uw < x + w:
            pieces.append((ux + uw, y, x + w - ux - uw, h))
        if y < uy < y + h:
            pieces.append((x, y, w, uy - y))
        if y < uy + uh < y + h:
            pieces.append((x, uy + uh, w, y + h - uy - uh))
    unique = list(dict.fromkeys(p for p in pieces if p[2] > 1e-9 and p[3] > 1e-9))
    return [p for i, p in enumerate(unique) if not any(
        i != j and q[0] <= p[0] and q[1] <= p[1]
        and q[0] + q[2] >= p[0] + p[2] and q[1] + q[3] >= p[1] + p[3]
        for j, q in enumerate(unique))]


class MyOptimizer(FloorplanOptimizer):
    """Deterministic constructive search; no training or label access."""

    def __init__(self, verbose=False):
        self.verbose = verbose

    def solve(self, block_count, area_targets, b2b_connectivity,
              p2b_connectivity, pins_pos, constraints, target_positions=None):
        n = int(block_count)
        if n == 0:
            return []
        areas = [float(v) for v in _rows(area_targets)[:n]]
        if len(areas) != n or any(a <= 0 or not math.isfinite(a) for a in areas):
            raise ValueError("Expected one positive finite area per block")
        const = _rows(constraints)
        targets = _rows(target_positions)
        dims, anchored = [], {}
        for i, area in enumerate(areas):
            fixed = bool(const[i][0])
            preplaced = bool(const[i][1])
            if fixed or preplaced:
                if i >= len(targets) or targets[i][2] <= 0 or targets[i][3] <= 0:
                    raise ValueError("Fixed/preplaced block needs allowed target dimensions")
                w, h = float(targets[i][2]), float(targets[i][3])
            else:
                w = math.sqrt(area)
                h = area / w  # Exact target area up to floating-point rounding.
            dims.append((w, h))
            if preplaced:
                anchored[i] = (float(targets[i][0]), float(targets[i][1]), w, h)

        # Convert only valid input edges; padded negative indices are ignored.
        edges = [(int(a), int(b), float(weight))
                 for a, b, weight in _rows(b2b_connectivity)
                 if 0 <= int(a) < n and 0 <= int(b) < n and weight > 0]
        pins = _rows(pins_pos)
        pin_edges = [(int(p), int(b), float(weight))
                     for p, b, weight in _rows(p2b_connectivity)
                     if 0 <= int(p) < len(pins) and 0 <= int(b) < n and weight > 0]
        neighbors = [[] for _ in range(n)]
        pin_neighbors = [[] for _ in range(n)]
        for a, b, weight in edges:
            neighbors[a].append((b, weight))
            neighbors[b].append((a, weight))
        for p, b, weight in pin_edges:
            pin_neighbors[b].append((pins[p], weight))

        def local_wire(i, rect, placed):
            cx, cy = rect[0] + rect[2] / 2, rect[1] + rect[3] / 2
            cost = sum(weight * (abs(cx - pin[0]) + abs(cy - pin[1]))
                       for pin, weight in pin_neighbors[i])
            for j, weight in neighbors[i]:
                if j in placed:
                    x, y, w, h = placed[j]
                    cost += weight * (abs(cx - x - w / 2) + abs(cy - y - h / 2))
            return cost

        x0 = min([0.0] + [r[0] for r in anchored.values()])
        y0 = min([0.0] + [r[1] for r in anchored.values()])
        right = max([x0] + [r[0] + r[2] for r in anchored.values()])
        top = max([y0] + [r[1] + r[3] for r in anchored.values()])
        total_area = sum(w * h for w, h in dims)
        side = math.sqrt(total_area)
        movable = [i for i in range(n) if i not in anchored]
        orders = [sorted(movable, key=lambda i: (-max(dims[i]), -areas[i], i)),
                  sorted(movable, key=lambda i: (-areas[i], i))]

        def quality(placed):
            # Input-only proxy; deliberately does not call the official scorer.
            xmin = min(r[0] for r in placed.values())
            ymin = min(r[1] for r in placed.values())
            xmax = max(r[0] + r[2] for r in placed.values())
            ymax = max(r[1] + r[3] for r in placed.values())
            bbox_area = (xmax - xmin) * (ymax - ymin)
            centers = [(placed[i][0] + placed[i][2] / 2,
                        placed[i][1] + placed[i][3] / 2) for i in range(n)]
            wire = sum(weight * (abs(centers[a][0] - centers[b][0])
                                + abs(centers[a][1] - centers[b][1]))
                       for a, b, weight in edges)
            wire += sum(weight * (abs(centers[b][0] - pins[p][0])
                                  + abs(centers[b][1] - pins[p][1]))
                        for p, b, weight in pin_edges)
            weights = sum(e[2] for e in edges) + sum(e[2] for e in pin_edges)
            return bbox_area / total_area + wire / max(weights * side, 1e-9)

        best, best_score, successful = None, math.inf, 0
        # A fixed bounded budget: 3 aspects x 5 scales x 2 orders = 30 attempts.
        for aspect in (0.75, 1.0, 1.5):
            for scale in (1.0, 1.2, 1.5, 2.0, 3.0):
                bw = max(side * scale * aspect, right - x0, max(w for w, h in dims))
                bh = max(side * scale / aspect, top - y0, max(h for w, h in dims))
                for order in orders:
                    placed = dict(anchored)
                    free = [(x0, y0, bw, bh)]
                    for rect in anchored.values():
                        free = _subtract(free, rect)
                    for i in order:
                        w, h = dims[i]
                        choice = None
                        for x, y, fw, fh in free:
                            if w > fw or h > fh:
                                continue
                            short, long = sorted((fw - w, fh - h))
                            # Four corners keep BSSF as the primary rule and
                            # allow input connections to break geometric ties.
                            for xx, yy in ((x, y), (x + fw - w, y),
                                           (x, y + fh - h), (x + fw - w, y + fh - h)):
                                rect = (xx, yy, w, h)
                                key = (short, long, local_wire(i, rect, placed), yy, xx)
                                if choice is None or key < choice[0]:
                                    choice = (key, rect)
                        if choice is None:
                            break
                        placed[i] = choice[1]
                        free = _subtract(free, choice[1])
                    if len(placed) == n:
                        successful += 1
                        score = quality(placed)
                        if score < best_score:
                            best, best_score = placed, score
        if best is None:
            # Always preserve hard constraints even if no bounded bin fits.
            # Place remaining blocks beside every anchored block in one shelf.
            best = dict(anchored)
            x = right + max(1e-6, side * 1e-9)
            for i in orders[0]:
                w, h = dims[i]
                best[i] = (x, y0, w, h)
                x += w + max(1e-6, side * 1e-9)
        if self.verbose:
            print(f"MaxRects: {successful}/30 bins packed; blocks={n}")
        return [tuple(float(v) for v in best[i]) for i in range(n)]
