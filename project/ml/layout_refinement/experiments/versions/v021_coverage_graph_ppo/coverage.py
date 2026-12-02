"""Coverage-oriented raw selection and stronger Actor control."""

from dataclasses import dataclass

import numpy as np

from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import (
    GuidedSearchConfig,
    GuidedTopologyRefiner,
)


@dataclass(frozen=True)
class CoverageSearchConfig(GuidedSearchConfig):
    """Stronger policy control plus a wider low-fidelity screen."""

    policy_children: int = 4
    policy_expand_every: int = 2
    policy_frontier_count: int = 32
    actor_shortlist: int = 2
    coverage_window: int = 16
    screen_lp: int = 1
    coverage_finalists: int = 4
    finalist_lp: int = 2
    use_prediction: bool = False

    def __post_init__(self):
        super().__post_init__()
        for name in (
            "policy_frontier_count",
            "actor_shortlist",
            "coverage_window",
            "screen_lp",
            "coverage_finalists",
            "finalist_lp",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.policy_frontier_count > self.frontier_limit:
            raise ValueError("policy frontier count exceeds frontier limit")
        if self.actor_shortlist > self.coverage_finalists:
            raise ValueError("actor shortlist exceeds coverage finalists")
        if self.coverage_finalists > self.coverage_window:
            raise ValueError("coverage finalists exceed coverage window")
        if self.screen_lp + self.finalist_lp < 1:
            raise ValueError("coverage evaluation requires positive LP work")


class CoverageGuide(GuidedTopologyRefiner):
    """v032 graph rules with configurable, stronger policy influence."""

    def __init__(self, policy, reference_model, post_model=None, config=None, **kwargs):
        config = CoverageSearchConfig() if config is None else config
        if not isinstance(config, CoverageSearchConfig):
            raise ValueError("expected CoverageSearchConfig")
        super().__init__(policy, reference_model, post_model, config, **kwargs)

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
        keep_policy = self.config.policy_frontier_count if self.config.use_policy else 0
        keep = sorted(nodes, key=lambda node: node.raw_cost)[: self.config.frontier_limit - keep_policy]
        if keep_policy:
            for node in sorted(nodes, key=lambda node: (-node.prior, node.raw_cost)):
                if len(keep) == self.config.frontier_limit:
                    break
                if node not in keep:
                    keep.append(node)
        return {node.topology: node for node in keep}


def _unique_by_geometry(nodes):
    unique, signatures = [], set()
    for node in nodes:
        signature = np.round(node.raw, 8).tobytes()
        if signature not in signatures:
            unique.append(node)
            signatures.add(signature)
    return unique


def coverage_nodes(env, limit, *, actor_count=0, seed=0):
    """Select raw-protected, structurally diverse candidates deterministically."""
    if limit < 1:
        return []
    ordered = _unique_by_geometry(
        sorted(
            (node for node in env.cache.values() if node is not env.root),
            key=lambda node: (node.raw_cost, node.depth),
        )
    )
    if not ordered:
        return []
    selected = [ordered[0]]
    selected_ids = {id(ordered[0])}

    def add(node):
        if id(node) not in selected_ids and len(selected) < limit:
            selected.append(node)
            selected_ids.add(id(node))
            return True
        return False

    if actor_count:
        near = ordered[: max(24, limit)]
        actor_added = 0
        for node in sorted(near, key=lambda node: (-node.prior, node.raw_cost)):
            if add(node):
                actor_added += 1
            if actor_added >= actor_count:
                break

    by_origin = {}
    for node in ordered:
        by_origin.setdefault(node.origin, node)
    for origin in sorted(by_origin):
        add(by_origin[origin])

    by_depth = {}
    for node in ordered:
        by_depth.setdefault(node.depth, node)
    for depth in sorted(by_depth):
        add(by_depth[depth])

    if len(selected) < limit:
        span = min(len(ordered), max(limit * 3, 32))
        for index in np.linspace(0, span - 1, min(limit - len(selected), span), dtype=int):
            add(ordered[int(index)])

    rng = np.random.default_rng(seed)
    if len(selected) < limit:
        for index in rng.permutation(len(ordered)):
            add(ordered[int(index)])
            if len(selected) >= limit:
                break
    return selected[:limit]
