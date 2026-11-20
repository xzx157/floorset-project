"""Place rectangles around predicted centers while respecting hard constraints."""

import math


def closest_origin(preferred_x, preferred_y, width, height, obstacles):
    """Choose a nearby nonoverlapping origin from eight candidate rows."""
    rows = {preferred_y, 0.0}
    for _, y, _, h in obstacles:
        rows.add(y + h)
        if y >= height:
            rows.add(y - height)

    best = (math.inf, 0.0, 0.0)
    for y in sorted(rows, key=lambda row: (abs(row - preferred_y), row))[:8]:
        blocked = sorted((ox, ox + ow) for ox, oy, ow, oh in obstacles
                         if y < oy + oh and oy < y + height)
        cursor = 0.0
        origins = []
        for left, right in blocked:
            if left - cursor >= width:
                origins.append(max(cursor, min(preferred_x, left - width)))
            cursor = max(cursor, right)
        # No fixed outline. The interval to the right is always available.
        origins.append(max(cursor, preferred_x))
        x = min(origins, key=lambda value: (abs(value - preferred_x), value))
        best = min(best, (math.hypot(x - preferred_x, y - preferred_y), y, x))
    return best[2], best[1]


def place_rectangles(centers, areas, constraints, known):
    area_values, flags, geometry = areas.tolist(), constraints.tolist(), known.tolist()
    positions = {i: tuple(geometry[i]) for i, flag in enumerate(flags) if flag[1] > 0}
    movable = sorted(set(range(len(areas))) - positions.keys(),
                     key=lambda i: (-area_values[i], i))
    for i in movable:
        if flags[i][0] > 0:
            w, h = geometry[i][2:]
        else:
            w = h = math.sqrt(area_values[i])
        cx, cy = centers[i]
        x, y = closest_origin(max(0.0, cx - w / 2), max(0.0, cy - h / 2),
                              w, h, positions.values())
        positions[i] = (x, y, w, h)
    return [positions[i] for i in range(len(areas))]
