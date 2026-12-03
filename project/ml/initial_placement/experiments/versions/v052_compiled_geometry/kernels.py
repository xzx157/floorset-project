"""Integer graph algorithms and unchanged-tolerance feasibility, without fastmath."""
import numpy as np
from numba import njit


@njit(nogil=True, cache=False)
def reduce_pairs(n, first, second, choices):
    keep = np.zeros(len(first), dtype=np.bool_)
    for axis in range(2):
        edges = np.full((n, n), -1, dtype=np.int64)
        counts = np.zeros((n, n), dtype=np.int64)
        degree = np.zeros(n, dtype=np.int64)
        for k in range(len(first)):
            if (choices[k] >= 2) != (axis == 1):
                continue
            a, b = first[k], second[k]
            if choices[k] != 0 and choices[k] != 2:
                a, b = b, a
            edges[a, b] = k
            counts[a, b] += 1
            degree[b] += 1
        order = np.empty(n, dtype=np.int64)
        for step in range(n):
            node = -1
            # Same smallest-index tie break as the original Python min heap.
            for j in range(n):
                if degree[j] == 0:
                    node = j
                    break
            if node < 0:
                return None
            order[step] = node
            degree[node] = -1
            for j in range(n):
                degree[j] -= counts[node, j]
        words = (n + 63) // 64
        reach = np.zeros((n, words), dtype=np.uint64)
        for step in range(n - 1, -1, -1):
            node = order[step]
            for position in range(n):
                other = order[position]
                edge = edges[node, other]
                if edge < 0:
                    continue
                word, bit = other // 64, np.uint64(1) << np.uint64(other % 64)
                if reach[node, word] & bit:
                    continue
                keep[edge] = True
                reach[node, word] |= bit
                for w in range(words):
                    reach[node, w] |= reach[other, w]
    return keep


@njit(nogil=True, cache=False)
def group_components(rectangles):
    n = len(rectangles)
    visited = np.zeros(n, dtype=np.bool_)
    pending = np.empty(n, dtype=np.int64)
    components = 0
    for root in range(n):
        if visited[root]:
            continue
        components += 1
        visited[root] = True
        pending[0] = root
        begin, end = 0, 1
        while begin < end:
            i = pending[begin]
            begin += 1
            for j in range(n):
                if visited[j]:
                    continue
                dx = min(rectangles[i, 0]+rectangles[i, 2], rectangles[j, 0]+rectangles[j, 2])-max(rectangles[i, 0], rectangles[j, 0])
                dy = min(rectangles[i, 1]+rectangles[i, 3], rectangles[j, 1]+rectangles[j, 3])-max(rectangles[i, 1], rectangles[j, 1])
                if dx >= 0 and dy >= 0 and (dx > 0 or dy > 0):
                    visited[j] = True
                    pending[end] = j
                    end += 1
    return components


@njit(nogil=True, cache=False)
def _valid(r, areas, flags, known):
    for i in range(len(r)):
        for k in range(4):
            if not np.isfinite(r[i, k]):
                return False
        if r[i, 0] < 0 or r[i, 1] < 0 or r[i, 2] <= 0 or r[i, 3] <= 0:
            return False
        rigid = flags[i, 0] > 0 or flags[i, 1] > 0
        if rigid:
            if r[i, 2] != known[i, 2] or r[i, 3] != known[i, 3]:
                return False
        elif abs(r[i, 2]*r[i, 3]/areas[i]-1) > .01:
            return False
        if flags[i, 1] > 0:
            if r[i, 0] != known[i, 0] or r[i, 1] != known[i, 1]:
                return False
        for j in range(i):
            dx = min(r[i, 0]+r[i, 2], r[j, 0]+r[j, 2])-max(r[i, 0], r[j, 0])
            dy = min(r[i, 1]+r[i, 3], r[j, 1]+r[j, 3])-max(r[i, 1], r[j, 1])
            if dx > 1e-6 and dy > 1e-6:
                return False
    return True


def valid_layout(rectangles, areas, flags, known):
    r = np.asarray(rectangles)
    return r.shape == (len(areas), 4) and _valid(r, areas, flags, known)


def warmup():
    indices = np.empty(0, dtype=np.int64)
    reduce_pairs(1, indices, indices, indices)
    r = np.array([[0., 0., 1., 1.]])
    group_components(r)
    valid_layout(r, np.ones(1), np.zeros((1, 5)), r.copy())
