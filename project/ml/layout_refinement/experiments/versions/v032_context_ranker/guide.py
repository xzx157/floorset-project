"""Finalist selection with a context-aware neural quality ranker."""

import numpy as np

from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.guide import (
    CrossMenuGuide,
    _unique_raw,
)
from project.ml.layout_refinement.experiments.versions.v029_tail_supervision.tail_value import (
    node_features,
)


class ContextGuide(CrossMenuGuide):
    def __init__(
        self,
        policy,
        reference_model,
        ranker,
        *,
        actor_slots=1,
        tail_start=6,
        tail_end=128,
        **kwargs,
    ):
        if ranker.metadata.get("role") != "tail_recovery":
            raise ValueError("expected a v032 context candidate ranker")
        super().__init__(
            policy,
            reference_model,
            actor_slots=actor_slots,
            actor_window=max(tail_end, 1),
            **kwargs,
        )
        if tail_start < 0 or tail_end <= tail_start:
            raise ValueError("tail window must be nonempty and start nonnegative")
        self.ranker = ranker
        self.tail_start = int(tail_start)
        self.tail_end = int(tail_end)

    def _shortlist(self, env, limit):
        if limit <= 0:
            return []
        ordered = _unique_raw(env)
        slots = min(self.actor_slots, limit)
        chosen = ordered[: limit - slots]
        indices = [
            rank
            for rank in range(self.tail_start, min(self.tail_end, len(ordered)))
            if ordered[rank] not in chosen and hasattr(ordered[rank], "actor_features")
        ]
        if slots and indices:
            nodes = [ordered[index] for index in indices]
            scores = self.ranker.score(
                node_features(nodes, self.policy, indices, len(ordered))
            )
            for index in np.argsort(-scores, kind="stable"):
                chosen.append(nodes[int(index)])
                if len(chosen) >= limit:
                    break
        for node in ordered:
            if len(chosen) >= limit:
                break
            if node not in chosen:
                chosen.append(node)
        return chosen[:limit]
