"""Deterministic candidate baskets for measuring shortlist coverage."""

import numpy as np


def unique_geometries(env):
    """Return non-root nodes ordered by raw cost with duplicate layouts removed."""
    ordered, signatures = [], set()
    for node in sorted(
        (node for node in env.cache.values() if node is not env.root),
        key=lambda node: (node.raw_cost, node.depth, repr(node.topology)),
    ):
        signature = np.round(np.asarray(node.raw, dtype=np.float64), 8).tobytes()
        if signature not in signatures:
            ordered.append(node)
            signatures.add(signature)
    return ordered


def actor_order(nodes, policy):
    """Rank feature-bearing candidates by the globally trained quality Actor."""
    eligible = [node for node in nodes if hasattr(node, "actor_features")]
    if not eligible:
        return []
    features = np.stack([node.actor_features for node in eligible])
    _, scores = policy._network("actor", features)
    order = sorted(
        range(len(eligible)),
        key=lambda index: (-float(scores[index]), eligible[index].raw_cost, index),
    )
    return [eligible[index] for index in order]


def cross_menu_shortlist(nodes, policy, limit, *, actor_slots=1, actor_window=64):
    """Match v024's raw-protected, one-Actor-slot finalist rule."""
    if limit < 1:
        return []
    ordered = list(nodes)
    if actor_slots < 0 or actor_slots > limit:
        raise ValueError("actor_slots must be between zero and limit")
    chosen = ordered[: max(0, limit - actor_slots)]
    ranked = actor_order(ordered[: min(len(ordered), max(actor_window, limit))], policy)
    for node in ranked:
        if len(chosen) >= limit:
            break
        if node not in chosen:
            chosen.append(node)
    for node in ordered:
        if len(chosen) >= limit:
            break
        if node not in chosen:
            chosen.append(node)
    return chosen[:limit]


def mixed_basket(
    nodes,
    policy,
    limit,
    *,
    raw_guard=6,
    actor_guard=6,
    seed=0,
):
    """Build one evaluation basket and retain why each candidate was admitted."""
    if limit < 1:
        return []
    ordered = list(nodes)
    if not ordered:
        return []
    raw_guard = min(max(0, int(raw_guard)), limit)
    actor_guard = min(max(0, int(actor_guard)), limit)
    selected, sources, selected_ids = [], {}, set()

    def add(node, source):
        if len(selected) >= limit or id(node) in selected_ids:
            return False
        selected.append(node)
        selected_ids.add(id(node))
        sources[id(node)] = source
        return True

    for node in ordered[:raw_guard]:
        add(node, "raw")
    if actor_guard:
        for node in actor_order(ordered, policy)[:actor_guard]:
            add(node, "actor")

    by_origin, by_depth = {}, {}
    for node in ordered:
        by_origin.setdefault(node.origin, node)
        by_depth.setdefault(node.depth, node)
    for node in by_origin.values():
        add(node, "origin")
    for node in by_depth.values():
        add(node, "depth")

    remaining = limit - len(selected)
    if remaining > 0:
        positions = np.linspace(0, len(ordered) - 1, num=min(remaining * 2, len(ordered)))
        for index in np.unique(np.rint(positions).astype(np.int64)):
            add(ordered[int(index)], "raw_span")
            if len(selected) >= limit:
                break

    rng = np.random.default_rng(seed)
    if len(selected) < limit:
        for index in rng.permutation(len(ordered)):
            add(ordered[int(index)], "random")
            if len(selected) >= limit:
                break
    return [(node, sources[id(node)]) for node in selected[:limit]]
