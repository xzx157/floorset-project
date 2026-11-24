"""Local supervised Actor with configurable finalist slot allocation."""

import numpy as np

from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.guide import StructuralGuide


def unique_raw(env):
    ordered, signatures = [], set()
    for node in sorted(
        (node for node in env.cache.values() if node is not env.root),
        key=lambda item: (item.raw_cost, item.depth),
    ):
        signature = np.round(node.raw, 8).tobytes()
        if signature not in signatures:
            ordered.append(node)
            signatures.add(signature)
    return ordered


class MultiSlotGuide(StructuralGuide):
    def __init__(self, policy, reference_model, *, actor_slots=1, actor_window=24, **kwargs):
        super().__init__(policy, reference_model, **kwargs)
        if actor_slots < 0 or actor_window < 1:
            raise ValueError("actor slots must be nonnegative and window positive")
        self.actor_slots = int(actor_slots)
        self.actor_window = int(actor_window)

    def _shortlist(self, env, limit):
        if limit <= 0:
            return []
        ordered = unique_raw(env)
        raw_count = max(1, limit - self.actor_slots)
        chosen = ordered[:raw_count]
        near = ordered[: max(self.actor_window, limit)]
        added = 0
        for node in sorted(near, key=lambda item: (-item.prior, item.raw_cost)):
            if node not in chosen:
                chosen.append(node)
                added += 1
            if added >= self.actor_slots or len(chosen) >= limit:
                break
        for node in ordered:
            if len(chosen) >= limit:
                break
            if node not in chosen:
                chosen.append(node)
        return chosen[:limit]
