"""Finalist selection with a supervised raw-tail recovery slot."""

import numpy as np

from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.guide import (
    CrossMenuGuide,
    _unique_raw,
)


class TailAwareGuide(CrossMenuGuide):
    def __init__(
        self,
        policy,
        reference_model,
        *,
        actor_slots=1,
        tail_start=6,
        tail_end=128,
        **kwargs,
    ):
        super().__init__(
            policy,
            reference_model,
            actor_slots=actor_slots,
            actor_window=max(tail_end, 1),
            **kwargs,
        )
        if tail_start < 0 or tail_end <= tail_start:
            raise ValueError("tail window must be nonempty and start nonnegative")
        self.tail_start = int(tail_start)
        self.tail_end = int(tail_end)

    def _shortlist(self, env, limit):
        if limit <= 0:
            return []
        ordered = _unique_raw(env)
        actor_slots = min(self.actor_slots, limit)
        raw_count = limit - actor_slots
        chosen = ordered[:raw_count]
        tail = [
            node
            for rank, node in enumerate(ordered)
            if self.tail_start <= rank < min(self.tail_end, len(ordered))
            and node not in chosen
            and hasattr(node, "actor_features")
        ]
        if actor_slots and tail:
            features = np.stack([node.actor_features for node in tail])
            _, scores = self.policy._network("actor", features)
            for index in np.argsort(-scores, kind="stable"):
                chosen.append(tail[int(index)])
                if len(chosen) >= raw_count + actor_slots:
                    break
        for node in ordered:
            if len(chosen) >= limit:
                break
            if node not in chosen:
                chosen.append(node)
        return chosen[:limit]


class TailValueGuide(TailAwareGuide):
    """Use an explicit full-cache raw-rank scorer for one tail slot."""

    def __init__(self, policy, reference_model, value_model, **kwargs):
        if value_model.metadata.get("role") != "tail_recovery":
            raise ValueError("expected a v029 tail recovery model")
        super().__init__(policy, reference_model, **kwargs)
        self.value_model = value_model

    def _shortlist(self, env, limit):
        if limit <= 0:
            return []
        from .tail_value import node_features

        ordered = _unique_raw(env)
        actor_slots = min(self.actor_slots, limit)
        raw_count = limit - actor_slots
        chosen = ordered[:raw_count]
        indices = [
            rank
            for rank in range(self.tail_start, min(self.tail_end, len(ordered)))
            if ordered[rank] not in chosen and hasattr(ordered[rank], "actor_features")
        ]
        if actor_slots and indices:
            nodes = [ordered[index] for index in indices]
            features = node_features(
                nodes,
                self.policy,
                indices,
                len(ordered),
            )
            scores = self.value_model.score(features)
            for index in np.argsort(-scores, kind="stable"):
                chosen.append(nodes[int(index)])
                if len(chosen) >= raw_count + actor_slots:
                    break
        for node in ordered:
            if len(chosen) >= limit:
                break
            if node not in chosen:
                chosen.append(node)
        return chosen[:limit]


class TailPortfolioGuide(TailAwareGuide):
    """Protect raw top four and reserve one slot for each tail ranker."""

    def __init__(self, policy, reference_model, value_model, **kwargs):
        if value_model.metadata.get("role") != "tail_recovery":
            raise ValueError("expected a v029 tail recovery model")
        super().__init__(policy, reference_model, actor_slots=2, **kwargs)
        self.value_model = value_model

    def _shortlist(self, env, limit):
        if limit <= 2:
            return super()._shortlist(env, limit)
        from .tail_value import node_features

        ordered = _unique_raw(env)
        chosen = ordered[: limit - 2]
        indices = [
            rank
            for rank in range(self.tail_start, min(self.tail_end, len(ordered)))
            if ordered[rank] not in chosen and hasattr(ordered[rank], "actor_features")
        ]
        tail = [ordered[index] for index in indices]
        if tail:
            features = np.stack([node.actor_features for node in tail])
            _, actor_scores = self.policy._network("actor", features)
            chosen.append(tail[int(np.argmax(actor_scores))])
            value_features = node_features(
                tail,
                self.policy,
                indices,
                len(ordered),
            )
            for index in np.argsort(-self.value_model.score(value_features), kind="stable"):
                node = tail[int(index)]
                if node not in chosen:
                    chosen.append(node)
                    break
        for node in ordered:
            if len(chosen) >= limit:
                break
            if node not in chosen:
                chosen.append(node)
        return chosen[:limit]


class GatedTailGuide(TailAwareGuide):
    """Replace raw slot six only when calibrated tail confidence is sufficient."""

    def __init__(self, policy, reference_model, classifier, **kwargs):
        if classifier.metadata.get("role") != "tail_recovery":
            raise ValueError("expected a v029 tail recovery classifier")
        super().__init__(policy, reference_model, actor_slots=1, **kwargs)
        self.classifier = classifier

    def _shortlist(self, env, limit):
        if limit <= 1:
            return super()._shortlist(env, limit)
        from .tail_value import node_features

        ordered = _unique_raw(env)
        indices = [
            rank
            for rank in range(self.tail_start, min(self.tail_end, len(ordered)))
            if ordered[rank] not in ordered[: limit - 1]
            and hasattr(ordered[rank], "actor_features")
        ]
        if not indices:
            return ordered[:limit]
        tail = [ordered[index] for index in indices]
        features = node_features(
            tail,
            self.policy,
            indices,
            len(ordered),
        )
        probabilities = self.classifier.predict_proba(features)
        chosen_index = int(np.argmax(probabilities))
        if float(probabilities[chosen_index]) < self.classifier.threshold:
            return ordered[:limit]
        return ordered[: limit - 1] + [tail[chosen_index]]
