"""Expose the trained Transformer geometry and direction heads to legalization."""

import time
import numpy as np
from .geometry import shared_shapes, group_tree, solver_flags, emit, valid_layout
from .kernels import LayoutQuality
from .neural_conic import repair
from .legalize import snap_tree, CALIBRATION
from .polish import primitives, quality_bound


def propose_neural(raw, rectangles, areas, flags, known, directions, contacts, b2b, p2b, pins, budget):
    started = time.perf_counter(); deadline = started+budget
    areas, flags, known, b2b, p2b, pins = [np.asarray(x, dtype=float) for x in (areas, flags, known, b2b, p2b, pins)]
    best = np.asarray(rectangles, dtype=float).copy()
    raw, index, groups = shared_shapes(np.asarray(raw, dtype=float), areas, flags, known)
    scale = np.sqrt(areas.sum())
    quality = LayoutQuality(areas, flags, b2b, p2b, pins)
    reference = max(1e-6, CALIBRATION['wire_distance_coefficient']*(quality.weights.sum()+quality.pin_weights.sum())*scale)
    q = LayoutQuality(areas/scale**2, flags, b2b, p2b, pins/scale, reference/scale)
    projection_flags = solver_flags(flags, known)
    tree = group_tree(raw/scale, flags, contacts)
    original = primitives(best, quality); stages = []; accepted = 0; winning = (1., 0.)
    for strict_group, strict_boundary in [(True, True), (False, True), (False, False)]:
        if time.perf_counter() >= deadline: break
        outputs = repair(raw/scale, areas/scale**2, projection_flags, known/scale, index, groups, tree,
                         directions, q, strict_group, strict_boundary, rounds=3, deadline=deadline)
        count = 0
        for output in outputs:
            candidate = emit(output*scale, flags, known, index < 0, raw)
            for option in [candidate, snap_tree(candidate, flags, tree)]:
                if not valid_layout(option, areas, flags, known): continue
                count += 1; after = primitives(option, quality); bound = quality_bound(original, after, quality.maximum)
                rank = (bound, np.log(max(after[0], 1e-12)/max(original[0], 1e-12))+np.log(after[1]/original[1]))
                if bound <= 1. and rank < winning:
                    best = option; winning = rank; accepted += 1
        stages.append(dict(group_hard=strict_group, boundary_hard=strict_boundary, outputs=len(outputs), feasible=count))
        if count: break
    return best.tolist(), dict(accepted=accepted, stages=stages, seconds=time.perf_counter()-started, budget=budget,
        original_primitives=original, final_primitives=primitives(best, quality),
        quality_multiplier_bound=quality_bound(original, primitives(best, quality), quality.maximum))
