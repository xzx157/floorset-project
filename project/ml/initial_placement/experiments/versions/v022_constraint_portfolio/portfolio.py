"""Use a second physics objective only for remaining movable soft violations."""

import time
import numpy as np
from .alternate import legalize as alternate
from .polish import polish, primitives, quality_bound
from .neighborhood import refine
from .kernels import LayoutQuality
from .geometry import valid_layout


def improve_residual(raw, rectangles, areas, flags, known, directions, contacts, b2b, p2b, pins):
    started = time.perf_counter()
    areas, flags, known, b2b, p2b, pins = [np.asarray(x, dtype=float) for x in (areas, flags, known, b2b, p2b, pins)]
    best = np.asarray(rectangles, dtype=float).copy()
    q = LayoutQuality(areas, flags, b2b, p2b, pins); before = primitives(best, q)
    unavoidable = sum(len({tuple(x) for x in np.round(best[m, 2:], 4)})-1 for m in q.groups[2])
    anchored = np.flatnonzero(flags[:, 1] > 0)
    if len(anchored):
        low = known[anchored, :2].min(0); high = (known[anchored, :2]+known[anchored, 2:]).max(0)
        for i in anchored:
            x, y, w, h = known[i]; code = int(flags[i, 4])
            if ((code&1 and x > low[0]+1e-6) or (code&2 and x+w < high[0]-1e-6) or
                (code&8 and y > low[1]+1e-6) or (code&4 and y+h < high[1]-1e-6)):
                unavoidable += 1
    triggered = before[2] > unavoidable
    bound = 1.; accepted = False; proposal = None
    if triggered:
        candidate, extra = alternate(raw, areas, flags, known, directions, contacts, b2b, p2b, pins, .004*len(best)+.1)
        candidate, qp = polish(candidate, areas, flags, known, b2b, p2b, pins, .0008*len(best))
        candidate, shape = refine(candidate, areas, flags, known, b2b, p2b, pins, .002*len(best), neural_rectangles=raw)
        candidate = np.asarray(candidate); after = primitives(candidate, q)
        bound = quality_bound(before, after, q.maximum)
        strict = after[0] < before[0]-1e-9 or after[1] < before[1]-1e-8 or after[2] < before[2]
        if bound <= 1. and strict and valid_layout(candidate, areas, flags, known): best = candidate; accepted = True
        proposal = dict(primitives=after, bound=bound, generation=extra, qp=qp, shape=shape)
    return best.tolist(), dict(triggered=bool(triggered), accepted=accepted, unavoidable_input_soft=unavoidable,
        original_primitives=before, final_primitives=primitives(best, q), proposal=proposal,
        quality_multiplier_bound=quality_bound(before, primitives(best, q), q.maximum), seconds=time.perf_counter()-started)
