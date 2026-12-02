"""Replay-Q-guided graph control with raw-protected quotas."""

import hashlib

import numpy as np

from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.guide import (
    CrossMenuGuide,
    _unique_raw,
)

from .features import candidate_context


def raw_q_rollout(env, guide, q_model, fast_limit, *, proposal_seed, steps=4):
    """Keep raw search control unchanged while annotating every menu with Q."""
    frontier = {env.root.topology: env.root}
    proposals = np.random.default_rng(proposal_seed)
    expansions, menus, best_raw = 0, [], float(env.root.raw_cost)
    while (
        frontier
        and expansions < 256
        and env.counts["fast_scores"] < fast_limit
        and env.counts["topology_trials"] < 16384
    ):
        parent = min(frontier.values(), key=lambda node: (node.raw_cost, node.depth))
        frontier.pop(parent.topology)
        if parent.depth >= guide.config.max_depth:
            continue
        nodes, _ = env.candidates(
            parent,
            guide.config.candidate_pool,
            guide.config.guided_swaps,
            16384,
            fast_limit,
            proposals,
            lambda: False,
        )
        expansions += 1
        menus.append(len(nodes))
        if not nodes:
            continue
        features = candidate_context(
            parent,
            nodes,
            guide.policy,
            initial_raw=env.root.raw_cost,
            best_raw_so_far=best_raw,
            step=expansions - 1,
            steps=steps,
        )
        scores = q_model.score(features)
        for node, row, score in zip(nodes, features, scores):
            node.q_features = np.asarray(row, dtype=np.float64)
            node.q_features.setflags(write=False)
            node.q_score = float(score)
        best_raw = min(best_raw, min(node.raw_cost for node in nodes))
        for node in _q_children(nodes, guide.config.children_per_expansion, 0):
            frontier[node.topology] = node
        if len(frontier) > guide.config.frontier_limit:
            ordered = sorted(frontier.values(), key=lambda node: node.raw_cost)
            frontier = {
                node.topology: node
                for node in ordered[: guide.config.frontier_limit]
            }
    canonical = sorted(
        (repr(node.topology), hashlib.sha256(node.raw.tobytes()).hexdigest())
        for node in env.cache.values()
    )
    return dict(
        fast_scores=env.counts["fast_scores"],
        expansions=expansions,
        menus=menus,
        max_depth=max(node.depth for node in env.cache.values()),
        cache_size=len(env.cache),
        cache_sha256=hashlib.sha256(repr(canonical).encode()).hexdigest(),
    )


def q_rollout(
    env,
    guide,
    q_model,
    fast_limit,
    *,
    proposal_seed,
    steps=4,
    q_children=2,
    q_parent_every=4,
    q_frontier_slots=16,
):
    frontier = {env.root.topology: env.root}
    proposals = np.random.default_rng(proposal_seed)
    rng = np.random.default_rng(proposal_seed + 7919)
    expansions, menus, best_raw = 0, [], float(env.root.raw_cost)
    while (
        frontier
        and expansions < 256
        and env.counts["fast_scores"] < fast_limit
        and env.counts["topology_trials"] < 16384
    ):
        if q_parent_every > 0 and expansions % q_parent_every == q_parent_every - 1:
            parent = min(
                frontier.values(),
                key=lambda node: (-getattr(node, "q_score", -np.inf), node.raw_cost),
            )
        else:
            parent = min(frontier.values(), key=lambda node: (node.raw_cost, node.depth))
        frontier.pop(parent.topology)
        if parent.depth >= guide.config.max_depth:
            continue
        nodes, _ = env.candidates(
            parent,
            guide.config.candidate_pool,
            guide.config.guided_swaps,
            16384,
            fast_limit,
            proposals,
            lambda: False,
        )
        expansions += 1
        menus.append(len(nodes))
        if not nodes:
            continue
        features = candidate_context(
            parent,
            nodes,
            guide.policy,
            initial_raw=env.root.raw_cost,
            best_raw_so_far=best_raw,
            step=expansions - 1,
            steps=steps,
        )
        scores = q_model.score(features)
        for node, row, score in zip(nodes, features, scores):
            node.q_features = np.asarray(row, dtype=np.float64)
            node.q_features.setflags(write=False)
            node.q_score = float(score)
        best_raw = min(best_raw, min(node.raw_cost for node in nodes))
        chosen = _q_children(nodes, guide.config.children_per_expansion, q_children)
        frontier.update((node.topology, node) for node in chosen)
        if len(frontier) > guide.config.frontier_limit:
            ordered = sorted(frontier.values(), key=lambda node: node.raw_cost)
            q_frontier_slots = max(0, min(q_frontier_slots, guide.config.frontier_limit))
            keep = ordered[: guide.config.frontier_limit - q_frontier_slots]
            for node in sorted(
                frontier.values(),
                key=lambda node: -getattr(node, "q_score", -np.inf),
            ):
                if not q_frontier_slots:
                    break
                if len(keep) == guide.config.frontier_limit:
                    break
                if node not in keep:
                    keep.append(node)
            frontier = {node.topology: node for node in keep}
    canonical = sorted(
        (repr(node.topology), hashlib.sha256(node.raw.tobytes()).hexdigest())
        for node in env.cache.values()
    )
    return dict(
        fast_scores=env.counts["fast_scores"],
        expansions=expansions,
        menus=menus,
        max_depth=max(node.depth for node in env.cache.values()),
        cache_size=len(env.cache),
        cache_sha256=hashlib.sha256(repr(canonical).encode()).hexdigest(),
    )


def _q_children(candidates, count, q_count):
    ordered = sorted(candidates, key=lambda node: (node.raw_cost, node.depth))
    chosen = ordered[: max(0, count - q_count)]
    for node in sorted(candidates, key=lambda node: -node.q_score):
        if len(chosen) >= count:
            break
        if node not in chosen:
            chosen.append(node)
    for node in ordered:
        if len(chosen) >= count:
            break
        if node not in chosen:
            chosen.append(node)
    return chosen


def raw_finalists(env, limit=6):
    return _unique_raw(env)[:limit]


def q_finalists(env, limit=6, q_slots=1):
    ordered = _unique_raw(env)
    chosen = ordered[: max(0, limit - q_slots)]
    scored = [
        node for node in ordered
        if node not in chosen and hasattr(node, "q_score")
    ]
    for node in sorted(scored, key=lambda item: -item.q_score):
        if len(chosen) >= limit:
            break
        chosen.append(node)
    for node in ordered:
        if len(chosen) >= limit:
            break
        if node not in chosen:
            chosen.append(node)
    return chosen[:limit]
