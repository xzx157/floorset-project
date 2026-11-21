"""Preserve the complete original result while exposing additional starts."""

import time
import numpy as np
from .kernels import LayoutQuality
from .legalize import legalize, CALIBRATION
from .contact_repair import repair_group_contacts
from .geometry import valid_layout
from .polish import primitives, quality_bound, polish


def search_extra(raw, rectangles, areas, flags, known, directions, contacts, b2b, p2b, pins, single_start):
    started = time.perf_counter()
    areas, flags, known, b2b, p2b, pins = [np.asarray(x, dtype=float) for x in (areas, flags, known, b2b, p2b, pins)]
    best = np.asarray(rectangles, dtype=float).copy()
    q = LayoutQuality(areas, flags, b2b, p2b, pins)
    scale = np.sqrt(areas.sum())
    q.wire_reference = max(1e-6, CALIBRATION['wire_distance_coefficient']*(q.weights.sum()+q.pin_weights.sum())*scale)
    before = primitives(best, q)
    mib = sum(len({tuple(x) for x in np.round(best[members, 2:], 4)})-1 for members in q.groups[2])
    trigger = single_start and (before[2] > mib or q(best) > 1.04*np.exp(2*mib/q.maximum))
    stages = []; accepted = 0; winning = (1., 0.)
    if trigger:
        _, extra, candidates = legalize(raw, areas, flags, known, directions, contacts, b2b, p2b, pins,
                                       seeds=[17, 41], return_candidates=True)
        seen = set()
        selected = []
        for _, route, candidate in sorted(candidates, key=lambda row: row[0]):
            key = candidate.tobytes()
            if key in seen: continue
            seen.add(key); selected.append((route, candidate))
            if len(selected) == 4: break
        for route, candidate in selected:
            repaired, _, _ = repair_group_contacts(candidate, flags, scale, q, rounds=8)
            if valid_layout(repaired, areas, flags, known): candidate = repaired
            candidate, diagnostics = polish(candidate, areas, flags, known, b2b, p2b, pins, .0004*len(areas))
            candidate = np.asarray(candidate)
            after = primitives(candidate, q); bound = quality_bound(before, after, q.maximum)
            rank = (bound, np.log(max(after[0], 1e-12)/max(before[0], 1e-12))+np.log(after[1]/before[1]))
            improved = valid_layout(candidate, areas, flags, known) and bound <= 1. and rank < winning
            stages.append(dict(route=route, accepted=bool(improved), quality_multiplier_bound=bound, polish=diagnostics))
            if improved: best = candidate; winning = rank; accepted += 1
    return best.tolist(), dict(triggered=bool(trigger), accepted=accepted, stages=stages,
        seconds=time.perf_counter()-started, original_primitives=before, final_primitives=primitives(best, q),
        quality_multiplier_bound=quality_bound(before, primitives(best, q), q.maximum))
