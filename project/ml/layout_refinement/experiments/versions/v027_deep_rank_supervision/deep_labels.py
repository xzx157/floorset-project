"""Diverse deep parent-menu collection for supervised candidate quality."""

import hashlib
from collections import Counter

import numpy as np

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    evaluate_node,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    StructuralEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v023_rank_supervised_actor_ppo.labels import (
    prepare_environment,
    select_label_indices,
)


def _parent_priority(node, depth_usage, origin_usage):
    return (
        depth_usage[node.depth],
        origin_usage[node.origin],
        node.raw_cost,
        node.depth,
    )


def collect_case(
    case,
    guide,
    *,
    menus=6,
    candidate_pool=64,
    labels_per_menu=12,
    lp_limit=4,
    geometry_seconds=60.,
    per_call_seconds=1.,
    seed=0,
):
    env, _, initial = prepare_environment(
        case,
        guide,
        base_seed=seed,
        geometry_seconds=geometry_seconds,
        per_call_seconds=per_call_seconds,
        lp_limit=lp_limit,
    )
    rng = np.random.default_rng(seed)
    parents = [env.root]
    used = set()
    depth_usage, origin_usage = Counter(), Counter()
    rows = []
    for menu_index in range(menus):
        available = [node for node in parents if node.topology not in used]
        if not available:
            break
        parent = min(available, key=lambda node: _parent_priority(node, depth_usage, origin_usage))
        used.add(parent.topology)
        depth_usage[parent.depth] += 1
        origin_usage[parent.origin] += 1
        nodes, actions = env.candidates(
            parent,
            candidate_pool,
            32,
            16384,
            menus * candidate_pool + 128,
            rng,
            lambda: False,
        )
        if len(nodes) < 2:
            continue
        features = env.move_features(
            parent,
            nodes,
            actions,
            guide.geometry_config.steps_per_episode,
        )
        indices = select_label_indices(nodes, labels_per_menu, rng)
        menu_id = hashlib.sha256(
            f"{case.group}:{menu_index}:{repr(parent.topology)}".encode()
        ).hexdigest()[:20]
        valid = 0
        for index in indices:
            record = evaluate_node(
                case,
                env,
                guide,
                nodes[index],
                base_seed=seed,
                geometry_seconds=geometry_seconds,
                per_call_seconds=per_call_seconds,
                lp_limit=lp_limit,
                include_official=False,
            )
            if record["layout"] is None or not np.isfinite(record["cost"]):
                continue
            rows.append(
                dict(
                    menu_id=menu_id,
                    group=case.group,
                    blocks=case.blocks,
                    source="deep_reference_perturbed",
                    parent=hashlib.sha256(repr(parent.topology).encode()).hexdigest()[:20],
                    features=[float(value) for value in features[index]],
                    raw_cost=float(nodes[index].raw_cost),
                    post_sizing_cost=float(record["cost"]),
                    origin=nodes[index].origin,
                    depth=int(nodes[index].depth),
                    parent_depth=int(parent.depth),
                    lp_calls=int(record["new_lp_calls"]),
                )
            )
            valid += 1
        if valid < 2:
            continue
        ordered = sorted(nodes, key=lambda node: (node.raw_cost, node.depth))
        parents.extend(ordered[: min(4, len(ordered))])
        if len(ordered) > 8:
            parents.append(ordered[len(ordered) // 2])
    return rows, initial
