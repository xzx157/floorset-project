"""Stock graph-search control for the structural v3 Actor."""

import numpy as np

from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import (
    SearchConfig,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import (
    GuidedSearchConfig,
)

from .observation import Policy


def _raw_unique(env, limit):
    ordered, signatures = [], set()
    for node in sorted(
        (node for node in env.cache.values() if node is not env.root),
        key=lambda node: node.raw_cost,
    ):
        signature = np.round(node.raw, 8).tobytes()
        if signature not in signatures:
            ordered.append(node)
            signatures.add(signature)
        if len(ordered) >= limit:
            break
    return ordered


class StructuralGuide:
    """Keep v032 inference control while changing only Actor observations."""

    def __init__(
        self,
        policy,
        reference_model,
        config=None,
        *,
        geometry_config=None,
        annealing=None,
    ):
        if policy.format != Policy.format:
            raise ValueError("structural guide requires an ecbl_ppo/v3 Actor")
        self.policy = policy
        self.reference_model = reference_model
        self.config = GuidedSearchConfig(use_prediction=False) if config is None else config
        if self.config.use_prediction:
            raise ValueError("structural v3 guide has no post-sizing predictor")
        self.geometry_config = SearchConfig() if geometry_config is None else geometry_config
        self.annealing = AnnealingConfig() if annealing is None else annealing

    @classmethod
    def from_checkpoint(cls, path, reference_model, config=None):
        return cls(Policy.load(path), reference_model, config)

    def _children(self, candidates):
        count = min(self.config.children_per_expansion, len(candidates))
        quality = sorted(candidates, key=lambda node: node.raw_cost)
        policy_count = min(count, self.config.policy_children) if self.config.use_policy else 0
        chosen = quality[: count - policy_count]
        if policy_count:
            for node in sorted(candidates, key=lambda node: (-node.prior, node.raw_cost)):
                if len(chosen) == count:
                    break
                if node not in chosen:
                    chosen.append(node)
        return chosen

    def _trim(self, frontier):
        if len(frontier) <= self.config.frontier_limit:
            return frontier
        nodes = list(frontier.values())
        keep_policy = min(len(nodes) // 8, len(nodes)) if self.config.use_policy else 0
        keep = sorted(nodes, key=lambda node: node.raw_cost)[
            : self.config.frontier_limit - keep_policy
        ]
        if keep_policy:
            for node in sorted(nodes, key=lambda node: (-node.prior, node.raw_cost)):
                if len(keep) == self.config.frontier_limit:
                    break
                if node not in keep:
                    keep.append(node)
        return {node.topology: node for node in keep}

    def raw_shortlist(self, env, limit):
        return _raw_unique(env, limit)

    def _shortlist(self, env, limit):
        if limit <= 0:
            return []
        ordered = _raw_unique(env, len(env.cache))
        policy_count = int(self.config.use_policy and limit > 0)
        quality_count = limit - policy_count
        chosen, signatures = [], set()
        for node in ordered:
            if len(chosen) >= quality_count:
                break
            signature = np.round(node.raw, 8).tobytes()
            if signature not in signatures:
                chosen.append(node)
                signatures.add(signature)
        if policy_count:
            near = ordered[: max(limit * 4, limit)]
            for node in sorted(near, key=lambda node: (-node.prior, node.raw_cost)):
                if node not in chosen and np.round(node.raw, 8).tobytes() not in signatures:
                    chosen.append(node)
                    break
        for node in ordered:
            if len(chosen) >= limit:
                break
            if node not in chosen:
                chosen.append(node)
        return chosen[:limit]
