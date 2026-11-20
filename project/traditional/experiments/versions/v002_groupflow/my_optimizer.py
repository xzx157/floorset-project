"""Group islands + connection-guided scanline placement, CPU-only.

Independently written experiment, not a claim of worldwide algorithmic novelty.
No B*-tree, annealing, MaxRects list, training, label access or scorer calls.
All search budgets and limitations are documented in the adjacent DESIGN.md.
"""

import math
from iccad2026_evaluate import FloorplanOptimizer


def _list(value):
    if value is None:
        return []
    return value.tolist() if hasattr(value, "tolist") else list(value)


def _median(points, default):
    total = sum(w for _, w in points)
    if total <= 0:
        return default
    accumulated = 0.0
    for value, weight in sorted(points):
        accumulated += weight
        if accumulated >= total / 2:
            return value
    return default


def _components(ids, positions):
    """Count edge-connected components without any reference-layout access."""
    remaining, count = set(ids), 0
    while remaining:
        queue = [remaining.pop()]
        count += 1
        while queue:
            x, y, w, h = positions[queue.pop()]
            for j in list(remaining):
                a, b, c, d = positions[j]
                vertical = (abs(x + w - a) < 1e-8 or abs(a + c - x) < 1e-8)
                horizontal = (abs(y + h - b) < 1e-8 or abs(b + d - y) < 1e-8)
                if ((vertical and min(y + h, b + d) > max(y, b) + 1e-8)
                        or (horizontal and min(x + w, a + c) > max(x, a) + 1e-8)):
                    remaining.remove(j)
                    queue.append(j)
    return count


class _Island:
    def __init__(self, ids, dims, mode):
        ordered = sorted(ids, key=lambda i: (-dims[i][1], i))
        if mode == 0:
            self.rows = [ordered]
        elif mode == 1:
            self.rows = [[i] for i in ordered]
        else:
            target = math.sqrt(sum(dims[i][0] * dims[i][1] for i in ids)) * 1.3
            self.rows, row, width = [], [], 0.0
            for i in ordered:
                if row and width + dims[i][0] > target:
                    self.rows.append(row)
                    row, width = [], 0.0
                row.append(i)
                width += dims[i][0]
            if row:
                self.rows.append(row)
        self.ids = list(ids)
        self.dims = dims
        self.w = max(sum(dims[i][0] for i in row) for row in self.rows)
        self.h = sum(max(dims[i][1] for i in row) for row in self.rows)
        self.local = self.decode(0.0, 0.0)

    def decode(self, x, y):
        result = {}
        for row in self.rows:
            cursor = x
            for i in row:
                w, h = self.dims[i]
                result[i] = (cursor, y, w, h)
                cursor += w  # Consecutive absolute edges share the same float.
            y += max(self.dims[i][1] for i in row)
        return result


class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose=False):
        self.verbose = verbose

    def solve(self, block_count, area_targets, b2b_connectivity,
              p2b_connectivity, pins_pos, constraints, target_positions=None):
        n = int(block_count)
        if n == 0:
            return []
        areas = [float(a) for a in _list(area_targets)[:n]]
        if len(areas) != n or any(not math.isfinite(a) or a <= 0 for a in areas):
            raise ValueError("Expected positive finite block areas")
        c, targets, pins = _list(constraints), _list(target_positions), _list(pins_pos)
        rigid = [bool(c[i][0] or c[i][1]) for i in range(n)]
        anchored, groups, mibs = {}, {}, {}
        for i in range(n):
            if rigid[i] and (i >= len(targets) or targets[i][2] <= 0 or targets[i][3] <= 0):
                raise ValueError("Missing allowed fixed/preplaced dimensions")
            if c[i][1]:
                anchored[i] = tuple(float(v) for v in targets[i])
            if c[i][3] > 0:
                groups.setdefault(int(c[i][3]), []).append(i)
            if c[i][2] > 0:
                mibs.setdefault(int(c[i][2]), []).append(i)
        edges = [(int(a), int(b), float(w)) for a, b, w in _list(b2b_connectivity)
                 if 0 <= int(a) < n and 0 <= int(b) < n and w > 0]
        pedges = [(int(p), int(b), float(w)) for p, b, w in _list(p2b_connectivity)
                  if 0 <= int(p) < len(pins) and 0 <= int(b) < n and w > 0]
        total_weight = sum(e[2] for e in edges) + sum(e[2] for e in pedges)
        links, plinks = [[] for _ in range(n)], [[] for _ in range(n)]
        for a, b, weight in edges:
            links[a].append((b, weight))
            links[b].append((a, weight))
        for p, b, weight in pedges:
            plinks[b].append((pins[p], weight))
        side = math.sqrt(sum(areas))
        norm = max(total_weight * side, 1e-9)
        nsoft = (sum(bool(c[i][4]) for i in range(n))
                 + sum(len(g) - 1 for g in groups.values())
                 + sum(len(g) - 1 for g in mibs.values()))
        boundary_count = max(sum(bool(c[i][4]) for i in range(n)), 1)

        def boundary_bad(rect, code, bounds):
            x, y, w, h = rect
            left, bottom, right, top = bounds
            return int(any(code & bit and abs(a - b) >= 1e-6 for bit, a, b in (
                (1, x, left), (2, x + w, right), (4, y + h, top), (8, y, bottom))))

        def quality(pos):
            bounds = (min(r[0] for r in pos.values()), min(r[1] for r in pos.values()),
                      max(r[0] + r[2] for r in pos.values()), max(r[1] + r[3] for r in pos.values()))
            centers = [(pos[i][0] + pos[i][2] / 2, pos[i][1] + pos[i][3] / 2) for i in range(n)]
            wire = sum(w * (abs(centers[a][0] - centers[b][0]) + abs(centers[a][1] - centers[b][1]))
                       for a, b, w in edges)
            wire += sum(w * (abs(centers[b][0] - pins[p][0]) + abs(centers[b][1] - pins[p][1]))
                        for p, b, w in pedges)
            violations = sum(boundary_bad(pos[i], int(c[i][4]), bounds) for i in range(n))
            violations += sum(_components(ids, pos) - 1 for ids in groups.values())
            violations += sum(len({(round(pos[i][2], 4), round(pos[i][3], 4)) for i in ids}) - 1
                              for ids in mibs.values())
            bbox = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
            # Input-only proxy, not a reproduction of the official score.
            return (0.5 * bbox / sum(areas) + wire / norm) * math.exp(2 * violations / max(nsoft, 1))

        best, best_quality, completed = None, math.inf, 0
        # 3 shape/group modes x 2 frame aspects x 3 frame scales = 18 attempts.
        for mode, ratio in enumerate((1.0, 0.8, 1.25)):
            dims = []
            for i, area in enumerate(areas):
                w = math.sqrt(area * ratio)
                dims.append((float(targets[i][2]), float(targets[i][3])) if rigid[i] else (w, area / w))
            # Unify compatible MIB shapes while keeping EVERY soft area within 1%.
            for ids in mibs.values():
                hard = [i for i in ids if rigid[i]]
                common = dims[hard[0]] if hard else (
                    math.sqrt(sum(areas[i] for i in ids) / len(ids) * ratio),
                    math.sqrt(sum(areas[i] for i in ids) / len(ids) / ratio))
                if all(rigid[i] or abs(common[0] * common[1] - areas[i]) / areas[i] < 0.009 for i in ids):
                    for i in ids:
                        if not rigid[i]:
                            dims[i] = common
            island_ids, assigned = [], set(anchored)
            for ids in groups.values():
                if not any(i in anchored for i in ids):
                    island_ids.append(ids)
                    assigned.update(ids)
            island_ids.extend([i] for i in range(n) if i not in assigned)
            islands = [_Island(ids, dims, mode) for ids in island_ids]
            x0 = min([0.0] + [r[0] for r in anchored.values()])
            y0 = min([0.0] + [r[1] for r in anchored.values()])
            right = max([x0] + [r[0] + r[2] for r in anchored.values()])
            top = max([y0] + [r[1] + r[3] for r in anchored.values()])
            for aspect in (0.8, 1.25):
                for scale in (1.2, 1.6, 2.2):
                    width = max(side * scale * aspect, right - x0,
                                max([u.w for u in islands] or [0]))
                    height = max(side * scale / aspect, top - y0,
                                 max([u.h for u in islands] or [0]))
                    frame = (x0, y0, x0 + width, y0 + height)
                    center = (x0 + width / 2, y0 + height / 2)
                    desired = [center for _ in range(n)]
                    # Jacobi updates: all nodes use the previous sweep, no data labels.
                    for _ in range(12):
                        new = list(desired)
                        for i in range(n):
                            if i in anchored:
                                x, y, w, h = anchored[i]
                                new[i] = (x + w / 2, y + h / 2)
                                continue
                            points = [(desired[j], w) for j, w in links[i]] + plinks[i]
                            weight = sum(w for _, w in points)
                            if weight:
                                new[i] = tuple(sum(p[k] * w for p, w in points) / weight for k in (0, 1))
                        desired = new
                    pos, obstacles, pending = dict(anchored), list(anchored.values()), list(islands)
                    while pending:
                        # Place boundary-heavy islands and islands connected to existing blocks first.
                        def priority(u):
                            return (sum(bool(c[i][4]) for i in u.ids),
                                    sum(w for i in u.ids for j, w in links[i] if j in pos),
                                    u.w * u.h, -min(u.ids))
                        unit = max(pending, key=priority)
                        pending.remove(unit)
                        members = set(unit.ids)
                        xp, yp, references = [], [], []
                        for i in unit.ids:
                            lx, ly, w, h = unit.local[i]
                            neighbors = [(j, weight) for j, weight in links[i] if j not in members]
                            refs = []
                            for j, weight in neighbors:
                                rect = pos.get(j)
                                point = (rect[0] + rect[2] / 2, rect[1] + rect[3] / 2) if rect else desired[j]
                                refs.append((point, weight))
                            refs.extend(plinks[i])
                            for point, weight in refs:
                                xp.append((point[0] - lx - w / 2, weight))
                                yp.append((point[1] - ly - h / 2, weight))
                            references.append((lx + w / 2, ly + h / 2, refs))
                        ideal_x = _median(xp, center[0] - unit.w / 2)
                        ideal_y = _median(yp, center[1] - unit.h / 2)
                        ys = {y0, frame[3] - unit.h, max(y0, min(ideal_y, frame[3] - unit.h))}
                        for ox, oy, ow, oh in obstacles:
                            ys.update((oy - unit.h, oy + oh))
                        ys = [y for y in ys if y0 <= y <= frame[3] - unit.h]
                        # Bound the per-unit search. Always retain both frame edges.
                        ys = set(sorted(ys, key=lambda y: (abs(y - ideal_y), y))[:16])
                        ys.update((y0, frame[3] - unit.h))
                        choice = None
                        for y in sorted(ys):
                            blocked = sorted((max(x0, ox), min(frame[2], ox + ow))
                                             for ox, oy, ow, oh in obstacles
                                             if oy < y + unit.h - 1e-9 and oy + oh > y + 1e-9)
                            cursor, spans = x0, []
                            for a, b in blocked:
                                if a > cursor:
                                    spans.append((cursor, a))
                                cursor = max(cursor, b)
                            if cursor < frame[2]:
                                spans.append((cursor, frame[2]))
                            for a, b in spans:
                                if b - a < unit.w:
                                    continue
                                for x in sorted({a, b - unit.w, max(a, min(ideal_x, b - unit.w))}):
                                    decoded = unit.decode(x, y)
                                    bad = sum(boundary_bad(decoded[i], int(c[i][4]), frame) for i in unit.ids)
                                    wire = sum(weight * (abs(x + lx - p[0]) + abs(y + ly - p[1]))
                                               for lx, ly, refs in references for p, weight in refs)
                                    rects = obstacles + [(x, y, unit.w, unit.h)]
                                    bbox = ((max(r[0] + r[2] for r in rects) - min(r[0] for r in rects))
                                            * (max(r[1] + r[3] for r in rects) - min(r[1] for r in rects)))
                                    score = (4 * bad / boundary_count + 4 * wire / norm
                                             + 0.2 * bbox / sum(areas))
                                    key = (score, y, x)
                                    if choice is None or key < choice[0]:
                                        choice = (key, x, y, decoded)
                        if choice is None:
                            break
                        _, x, y, decoded = choice
                        pos.update(decoded)
                        obstacles.append((x, y, unit.w, unit.h))
                    if len(pos) == n:
                        completed += 1
                        value = quality(pos)
                        if value < best_quality:
                            best, best_quality = pos, value
            if best is None:
                # Guaranteed geometric fallback for valid, mutually disjoint anchors.
                fallback, x = dict(anchored), right + max(1e-5, side * 1e-8)
                for unit in islands:
                    fallback.update(unit.decode(x, y0))
                    x += unit.w + max(1e-5, side * 1e-8)
                value = quality(fallback)
                if value < best_quality:
                    best, best_quality = fallback, value
        if self.verbose:
            print(f"GroupFlow: {completed}/18 frames complete; blocks={n}; proxy={best_quality:.6f}")
        return [tuple(float(v) for v in best[i]) for i in range(n)]
