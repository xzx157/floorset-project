"""Close grouping gaps by short, hard-feasible component translations."""

import numpy as np
import time


def connected_components(rectangles, members):
    parents = {int(i): int(i) for i in members}

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for offset, i in enumerate(members):
        for j in members[offset+1:]:
            a, b = rectangles[i], rectangles[j]
            overlap = np.minimum(a[:2]+a[2:], b[:2]+b[2:])-np.maximum(a[:2], b[:2])
            if overlap.min() >= 0. and overlap.max() > 0.:
                parents[root(int(j))] = root(int(i))
    groups = {}
    for i in members:
        groups.setdefault(root(int(i)), []).append(int(i))
    return list(groups.values())


def repair_group_contacts(rectangles, flags, scale, quality, rounds=12,deadline=float('inf')):
    current = rectangles.copy()
    best_score = quality(current)
    accepted = 0
    quantum = 2.0**-24
    for _ in range(rounds):
        if time.perf_counter()>=deadline:break
        moves = []
        seen = set()
        for group in np.unique(flags[:, 3]):
            if group <= 0:
                continue
            members = np.flatnonzero(flags[:, 3] == group)
            components = connected_components(current, members)
            if len(components) < 2:
                continue
            for component in components:
                if (flags[component, 1] > 0).any():
                    continue
                other = [int(i) for i in members if i not in component]
                for i in component:
                    a = current[i]
                    for j in other:
                        b = current[j]
                        vertical_margin = min(a[3], b[3])*0.02
                        horizontal_margin = min(a[2], b[2])*0.02
                        dy = np.clip(0., b[1]-a[1]-a[3]+vertical_margin, b[1]+b[3]-a[1]-vertical_margin)
                        dx = np.clip(0., b[0]-a[0]-a[2]+horizontal_margin, b[0]+b[2]-a[0]-horizontal_margin)
                        proposals = ((b[0]+b[2]-a[0], dy), (b[0]-a[0]-a[2], dy),
                                     (dx, b[1]+b[3]-a[1]), (dx, b[1]-a[1]-a[3]))
                        for proposal in proposals:
                            delta = np.round(np.asarray(proposal)/quantum)*quantum
                            distance = np.linalg.norm(delta)/scale
                            key = (tuple(component), tuple(delta))
                            if distance <= 0 or distance > 0.2 or key in seen:
                                continue
                            seen.add(key)
                            moves.append((distance, component, delta))
        if not moves:
            break
        moves.sort(key=lambda move: move[0])
        winner = None
        for _, component, delta in moves[:64]:
            if time.perf_counter()>=deadline:break
            moving = current[component].copy()
            moving[:, :2] += delta
            if (moving[:, :2] < 0).any():
                continue
            mask = np.ones(len(current), dtype=bool)
            mask[component] = False
            rest = current[mask]
            overlap = np.minimum(moving[:, None, :2]+moving[:, None, 2:], rest[None, :, :2]+rest[None, :, 2:]) - np.maximum(moving[:, None, :2], rest[None, :, :2])
            if (overlap > 1e-6).all(-1).any():
                continue
            candidate = current.copy()
            candidate[component] = moving
            score = quality(candidate)
            if score < best_score-1e-6:
                best_score = score
                winner = candidate
        if winner is None:
            break
        current = winner
        accepted += 1
    return current, best_score, accepted
