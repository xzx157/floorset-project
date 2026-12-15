"""Budgeted probes of independent ECBL children from a frozen legal parent."""

import time

import numpy as np

from project.ml.initial_placement.experiments.versions.v020_refined_reference.kernels import LayoutQuality
from project.ml.initial_placement.experiments.versions.v020_refined_reference.polish import quality_bound
from project.ml.initial_placement.experiments.versions.v050_ecbl_slot_search.search import (
    _admissible, _counts, _target_blocks,
)
from project.ml.initial_placement.experiments.versions.v050_ecbl_slot_search.slots import ReferenceSlots
from project.ml.layout_refinement.geometry import check_layout, evaluate_soft_constraints
from ..v003_topology_ppo.ecbl import Incompatible
from .rooms import decode, menu


def _area(x):
    return float(np.prod((x[:, :2] + x[:, 2:]).max(axis=0) - x[:, :2].min(axis=0)))


class RoomProbes:
    def __init__(self, problem, layout, slots=None):
        self.problem, self.layout = problem, layout
        self.actions = []
        self.features = np.empty((0, 0))
        q = self.quality = LayoutQuality(problem.area_targets, problem.constraints,
                                         problem.b2b_connectivity, problem.p2b_connectivity,
                                         problem.pins_pos)
        active, peers = _target_blocks(problem, q, layout)
        if not active:
            return
        try:
            self.slots = ReferenceSlots.from_layout(layout) if slots is None else slots
        except Incompatible:
            return
        self.actions, self.features = menu(problem, layout, self.slots, active, peers, q)
        self.before = _counts(evaluate_soft_constraints(problem, layout))
        self.origin = q.wire(layout), _area(layout), sum(self.before)

    def probe(self, index):
        act = self.actions[index]
        candidate, kind = decode(self.problem, self.layout, self.slots, self.quality, act)
        if candidate is None:
            return None
        moved = [act.block, act.room] if act.room < len(candidate) else [act.block]
        if not _admissible(candidate, moved) or not np.all(candidate[:, :2] >= 0.):
            return None
        after = _counts(evaluate_soft_constraints(self.problem, candidate))
        if sum(after) >= self.origin[2] or any(a > b for a, b in zip(after, self.before)):
            return None
        values = self.quality.wire(candidate), _area(candidate), sum(after)
        bound = quality_bound(self.origin, values, self.quality.maximum)
        if not bound < 1. or not check_layout(self.problem, candidate).is_feasible:
            return None
        return candidate, float(bound), kind


def refine(problem, layout, *, policy, budget, slots=None):
    started = time.perf_counter()
    stats = dict(actions=0, trials=0, accepted=False, bound=1.)
    best = layout
    if budget > 0 and len(layout):
        env = RoomProbes(problem, layout, slots)
        stats["actions"] = len(env.actions)
        available = np.ones(len(env.actions), dtype=bool)
        for remaining in range(budget, 0, -1):
            if not available.any():
                break
            idx = (policy.choose(env.features, available, remaining) if policy is not None
                   else int(available.argmax()))
            if idx < 0:
                break
            available[idx] = False
            stats["trials"] += 1
            result = env.probe(idx)
            if result:
                best, bound, kind = result
                stats.update(accepted=True, bound=bound, kind=kind, index=idx)
                break
    return best, stats | {"seconds": time.perf_counter() - started}
