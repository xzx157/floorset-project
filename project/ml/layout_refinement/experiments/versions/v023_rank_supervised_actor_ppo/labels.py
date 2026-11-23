"""Reference-only menus labelled by actual post-sizing candidate costs."""

import hashlib
from pathlib import Path

import numpy as np

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    evaluate_node,
    load_reference_model,
    load_reference_policy,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.guide import (
    StructuralGuide,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
    StructuralEnvironment,
)


def make_base_policy():
    parent, parent_sha256 = load_reference_policy()
    return Policy.from_v2(parent), parent_sha256


def make_guide(policy, reference_model):
    return StructuralGuide(policy, reference_model)


def prepare_environment(case, guide, *, base_seed, geometry_seconds, per_call_seconds, lp_limit):
    env = StructuralEnvironment(
        case.problem,
        case.initial.layout,
        guide.geometry_config.extend_factor,
        guide.reference_model,
        max_depth=guide.config.max_depth,
    )
    initial = evaluate_node(
        case,
        env,
        guide,
        env.root,
        base_seed=base_seed,
        geometry_seconds=geometry_seconds,
        per_call_seconds=per_call_seconds,
        lp_limit=lp_limit,
        include_official=False,
    )
    if initial["layout"] is None:
        layout = np.asarray(case.initial.layout, dtype=float).copy()
    else:
        layout = np.asarray(initial["layout"], dtype=float)
    return env, layout, initial


def select_label_indices(nodes, count, rng):
    """Select raw-protected, origin/depth-diverse candidates for costly labels."""
    if count < 1:
        return []
    count = min(count, len(nodes))
    ordered = sorted(range(len(nodes)), key=lambda index: (nodes[index].raw_cost, nodes[index].depth))
    selected = []

    def add(index):
        if index not in selected and len(selected) < count:
            selected.append(int(index))

    add(ordered[0])
    by_origin = {}
    by_depth = {}
    for index in ordered:
        by_origin.setdefault(nodes[index].origin, index)
        by_depth.setdefault(nodes[index].depth, index)
    for origin in sorted(by_origin):
        add(by_origin[origin])
    for depth in sorted(by_depth):
        add(by_depth[depth])
    for index in ordered[: min(len(ordered), max(12, count))]:
        add(index)
    if len(selected) < count:
        for index in rng.permutation(len(nodes)):
            add(int(index))
            if len(selected) >= count:
                break
    return selected


def collect_case(
    case,
    guide,
    *,
    menus=2,
    candidate_pool=64,
    labels_per_menu=12,
    lp_limit=4,
    geometry_seconds=60.,
    per_call_seconds=1.,
    seed=0,
):
    env, baseline_layout, initial = prepare_environment(
        case,
        guide,
        base_seed=seed,
        geometry_seconds=geometry_seconds,
        per_call_seconds=per_call_seconds,
        lp_limit=lp_limit,
    )
    rng = np.random.default_rng(seed)
    parent = env.root
    rows = []
    for menu_index in range(menus):
        nodes, actions = env.candidates(
            parent,
            candidate_pool,
            32,
            16384,
            menus * candidate_pool + 64,
            rng,
            lambda: False,
        )
        if len(nodes) < 2:
            break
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
                    source="reference_perturbed",
                    parent=hashlib.sha256(repr(parent.topology).encode()).hexdigest()[:20],
                    features=[float(value) for value in features[index]],
                    raw_cost=float(nodes[index].raw_cost),
                    post_sizing_cost=float(record["cost"]),
                    origin=nodes[index].origin,
                    depth=int(nodes[index].depth),
                    lp_calls=int(record["new_lp_calls"]),
                )
            )
            valid += 1
        if valid < 2:
            break
        parent = min(nodes, key=lambda node: node.raw_cost)
    return rows, baseline_layout, initial
