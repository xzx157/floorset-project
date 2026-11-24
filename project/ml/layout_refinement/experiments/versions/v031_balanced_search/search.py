"""Diverse topology expansion and fixed-LP multi-stage finalist selection."""

import numpy as np

from project.ml.layout_refinement.experiments.versions.v028_cache_oracle.basket import (
    unique_geometries,
)


def select_parents(frontier, count):
    """Select raw and structural representatives from a frontier."""
    nodes = sorted(frontier.values(), key=lambda node: (node.raw_cost, node.depth))
    if count < 1 or not nodes:
        return []
    chosen, selected = [], set()

    def add(node):
        if len(chosen) < count and id(node) not in selected:
            chosen.append(node)
            selected.add(id(node))

    add(nodes[0])
    add(max(nodes, key=lambda node: (node.depth, -node.raw_cost)))
    by_origin = {}
    for node in nodes:
        by_origin.setdefault(node.origin, node)
    for node in by_origin.values():
        add(node)
    if len(chosen) < count:
        positions = np.linspace(0, len(nodes) - 1, num=count * 2, dtype=int)
        for index in positions:
            add(nodes[int(index)])
            if len(chosen) >= count:
                break
    for node in nodes:
        add(node)
        if len(chosen) >= count:
            break
    return chosen


def select_children(candidates, count):
    """Keep a raw core and reserve slots for origin/depth representatives."""
    if count < 1 or not candidates:
        return []
    ordered = sorted(candidates, key=lambda node: (node.raw_cost, node.depth))
    raw_count = min(count, max(1, count // 2))
    chosen, selected = [], set()

    def add(node):
        if len(chosen) < count and id(node) not in selected:
            chosen.append(node)
            selected.add(id(node))

    for node in ordered[:raw_count]:
        add(node)
    by_origin = {}
    for node in ordered:
        by_origin.setdefault(node.origin, node)
    for node in by_origin.values():
        add(node)
    by_depth = {}
    for node in ordered:
        by_depth.setdefault(node.depth, node)
    for node in by_depth.values():
        add(node)
    for node in ordered:
        add(node)
        if len(chosen) >= count:
            break
    return chosen


def diverse_rollout(env, guide, fast_limit, *, proposal_seed):
    """Use four-parent batches without exceeding the stock fast-score budget."""
    frontier = {env.root.topology: env.root}
    proposals = np.random.default_rng(proposal_seed)
    expansions, batches, menus = 0, 0, []
    batch_size = guide.config.candidate_pool
    parent_count = 4
    child_count = guide.config.children_per_expansion
    while (
        frontier
        and expansions < 256
        and env.counts["fast_scores"] < fast_limit
        and env.counts["topology_trials"] < 16384
    ):
        remaining = fast_limit - env.counts["fast_scores"]
        if batches == 0:
            parents = [env.root]
        else:
            parents = select_parents(frontier, min(parent_count, len(frontier)))
        if not parents:
            break
        per_parent = max(1, min(batch_size, remaining) // len(parents))
        candidates = []
        for parent in parents:
            frontier.pop(parent.topology, None)
            if parent.depth >= guide.config.max_depth:
                continue
            nodes, _ = env.candidates(
                parent,
                per_parent,
                min(guide.config.guided_swaps, per_parent),
                16384,
                fast_limit,
                proposals,
                lambda: False,
            )
            expansions += 1
            menus.append(len(nodes))
            candidates.extend(nodes)
        batches += 1
        for node in select_children(candidates, child_count):
            frontier[node.topology] = node
        if len(frontier) > guide.config.frontier_limit:
            ordered = sorted(
                frontier.values(),
                key=lambda node: (node.raw_cost, node.depth),
            )
            frontier = {
                node.topology: node
                for node in ordered[: guide.config.frontier_limit]
            }
    return dict(
        fast_scores=env.counts["fast_scores"],
        expansions=expansions,
        batches=batches,
        menus=menus,
        max_depth=max(node.depth for node in env.cache.values()),
        unique_topologies=len(env.cache),
    )


def full_finalists(env, limit=6):
    return unique_geometries(env)[:limit]


def screening_finalists(env, limit=8):
    """Build a raw-protected basket for one-LP screening."""
    ordered = unique_geometries(env)
    if limit < 1 or not ordered:
        return []
    chosen, selected = [], set()

    def add(node):
        if len(chosen) < limit and id(node) not in selected:
            chosen.append(node)
            selected.add(id(node))

    for node in ordered[: min(4, len(ordered))]:
        add(node)
    by_origin = {}
    for node in ordered:
        by_origin.setdefault(node.origin, node)
    for node in by_origin.values():
        add(node)
    if len(chosen) < limit:
        span = min(len(ordered), max(limit * 6, limit))
        positions = np.linspace(0, span - 1, num=min(limit, span), dtype=int)
        for index in positions:
            add(ordered[int(index)])
            if len(chosen) >= limit:
                break
    for node in ordered:
        add(node)
        if len(chosen) >= limit:
            break
    return chosen
