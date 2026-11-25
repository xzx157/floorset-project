"""Keep raw calibrated graph search; predict only inside the final shortlist."""

from dataclasses import dataclass
import numpy as np

from ..v013_calibrated_quality.search import (
    GuidedTopologyRefiner as PreviousRefiner, GuidedSearchConfig as PreviousConfig,
    GuidedSearchBudget, GuidedSearchResult,
)
from ..v014_bounded_quality.search import GuidedTopologyRefiner as ModelLoader
from ..v014_bounded_quality.models import predicted_components


@dataclass(frozen=True)
class GuidedSearchConfig(PreviousConfig):
    use_prediction: bool = False
    raw_keep: int = 1
    window_multiplier: int = 4

    def __post_init__(self):
        super().__post_init__()
        if (self.use_prediction or isinstance(self.raw_keep, bool) or not isinstance(self.raw_keep, int)
                or not 0 <= self.raw_keep <= self.finalists or isinstance(self.window_multiplier, bool)
                or not isinstance(self.window_multiplier, int) or self.window_multiplier < 1):
            raise ValueError("deferred prediction requires a raw frontier and valid shortlist allocations")


class GuidedTopologyRefiner(PreviousRefiner):
    def __init__(self, policy, reference_model, post_model, config=None, *, geometry_config=None, annealing=None):
        config = GuidedSearchConfig() if config is None else config
        if not isinstance(config, GuidedSearchConfig):
            raise ValueError("expected deferred quality configuration")
        super().__init__(policy, reference_model, None, config,
                         geometry_config=geometry_config, annealing=annealing)
        self.shortlist_model = post_model
        self._selection = {}

    @classmethod
    def from_checkpoints(cls, actor_path, reference_path, post_path, config=None):
        loaded = ModelLoader.from_checkpoints(actor_path, reference_path, post_path)
        return cls(loaded.policy, loaded.reference_model, loaded.post_model, config,
                   geometry_config=loaded.geometry_config, annealing=loaded.annealing)

    def _shortlist(self, env, limit):
        if limit <= 0:
            return []
        ordered, signatures = [], set()
        for node in sorted((n for n in env.cache.values() if n is not env.root), key=lambda n: n.snapshot.cost):
            signature = np.round(node.raw, 8).tobytes()
            if signature not in signatures:
                ordered.append(node)
                signatures.add(signature)
        pool = ordered[:max(limit, self.config.window_multiplier * limit)]
        if not pool:
            return []
        residuals = self.shortlist_model.tree_predictions(env.observations(pool))
        physical = predicted_components([node.raw_metrics for node in pool], residuals)
        costs = env.objective.from_metrics(physical[:, :, 0], physical[:, :, 1], physical[:, :, 2])
        risk = float(self.shortlist_model.metadata.get("risk", 0.))
        blend = float(self.shortlist_model.metadata.get("blend", 1.))
        if not 0 <= risk <= 10 or not 0 <= blend <= 1:
            raise ValueError("invalid learned shortlist score allocation")
        mean, spread = costs.mean(axis=0), costs.std(axis=0)
        predicted = (1 - blend) * np.array([n.raw_cost for n in pool]) + blend * (mean + risk * spread)
        raw_count = min(self.config.raw_keep, limit, len(pool))
        chosen = pool[:raw_count]
        policy_count = int(self.config.use_policy and len(chosen) < limit)
        prediction_limit = max(len(chosen), limit - policy_count)
        for index in np.argsort(predicted, kind="stable"):
            if len(chosen) >= prediction_limit:
                break
            if pool[index] not in chosen:
                chosen.append(pool[index])
        if policy_count:
            for node in sorted(pool, key=lambda n: (-n.prior, n.raw_cost)):
                if node not in chosen:
                    chosen.append(node)
                    break
        for node in ordered:
            if len(chosen) >= limit:
                break
            if node not in chosen:
                chosen.append(node)
        forecasts = []
        for node, metrics, score, deviation in zip(pool, physical.mean(axis=0), predicted, spread):
            node.predicted_metrics = metrics
            forecasts.append(dict(raw_cost=node.raw_cost, predicted_cost=float(score),
                                  prediction_spread=float(deviation), depth=node.depth,
                                  selected_order=chosen.index(node) if node in chosen else None))
        self._selection = dict(prediction_calls=1, prediction_candidates=len(pool), protected_raw=raw_count,
                               forecasts=forecasts, quality_model_format=self.shortlist_model.format)
        return chosen[:limit]

    def refine(self, problem, initial, budget=None):
        self._selection = dict(prediction_calls=0, prediction_candidates=0)
        result = super().refine(problem, initial, budget)
        result.diagnostics["quality_prediction_stage"] = "shortlist_only"
        result.diagnostics["deferred_prediction"] = self._selection
        return result
