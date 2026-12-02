"""Cross-menu finalist selection using globally comparable Actor scores."""

import numpy as np

from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.guide import StructuralGuide


def _unique_raw(env):
    ordered, signatures = [], set()
    for node in sorted(
        (node for node in env.cache.values() if node is not env.root),
        key=lambda node: (node.raw_cost, node.depth),
    ):
        signature = np.round(node.raw, 8).tobytes()
        if signature not in signatures:
            ordered.append(node)
            signatures.add(signature)
    return ordered


class CrossMenuGuide(StructuralGuide):
    def __init__(self, policy, reference_model, *, actor_slots=1, actor_window=64, **kwargs):
        super().__init__(policy, reference_model, **kwargs)
        if actor_slots < 0 or actor_window < 1:
            raise ValueError("actor slots must be nonnegative and window positive")
        self.actor_slots = int(actor_slots)
        self.actor_window = int(actor_window)

    def _shortlist(self, env, limit):
        if limit <= 0:
            return []
        ordered = _unique_raw(env)
        chosen = ordered[: min(1, limit)]
        if self.actor_slots and len(chosen) < limit:
            near = [node for node in ordered[: self.actor_window] if hasattr(node, "actor_features")]
            if near:
                features = np.stack([node.actor_features for node in near])
                _, scores = self.policy._network("actor", features)
                for index in np.argsort(-scores, kind="stable"):
                    node = near[int(index)]
                    if node not in chosen:
                        chosen.append(node)
                    if len(chosen) >= min(limit, 1 + self.actor_slots):
                        break
        for node in ordered:
            if len(chosen) >= limit:
                break
            if node not in chosen:
                chosen.append(node)
        return chosen[:limit]


class HybridGuide(StructuralGuide):
    """Protect raw, one local-prior slot, and one cross-menu score slot."""

    def __init__(self, local_policy, reference_model, cross_policy, *, actor_window=64, **kwargs):
        super().__init__(local_policy, reference_model, **kwargs)
        if cross_policy.format != local_policy.format:
            raise ValueError("local and cross policies must share the v3 schema")
        self.cross_policy = cross_policy
        self.actor_window = int(actor_window)
        if self.actor_window < 1:
            raise ValueError("actor_window must be positive")

    def _shortlist(self, env, limit):
        if limit <= 0:
            return []
        ordered = _unique_raw(env)
        if limit <= 3:
            return ordered[:limit]
        raw_count = limit - 2
        chosen = ordered[:raw_count]
        near_local = ordered[: max(limit * 4, limit)]
        for node in sorted(near_local, key=lambda item: (-item.prior, item.raw_cost)):
            if node not in chosen:
                chosen.append(node)
                break
        near_cross = [node for node in ordered[: self.actor_window] if hasattr(node, "actor_features")]
        if near_cross and len(chosen) < limit:
            features = np.stack([node.actor_features for node in near_cross])
            _, scores = self.cross_policy._network("actor", features)
            for index in np.argsort(-scores, kind="stable"):
                node = near_cross[int(index)]
                if node not in chosen:
                    chosen.append(node)
                    break
        for node in ordered:
            if len(chosen) >= limit:
                break
            if node not in chosen:
                chosen.append(node)
        return chosen[:limit]
