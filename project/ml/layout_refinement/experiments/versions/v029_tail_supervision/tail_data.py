"""Collect raw-tail candidates with actual post-sizing quality labels."""

import hashlib

import numpy as np

from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import (
    GuidedSearchConfig,
)
from project.ml.layout_refinement.experiments.versions.v018_graph_ppo.rollout import (
    graph_rollout,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    evaluate_node,
)
from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.environment import (
    CrossMenuEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.guide import (
    CrossMenuGuide,
)
from project.ml.layout_refinement.experiments.versions.v028_cache_oracle.basket import (
    mixed_basket,
    unique_geometries,
)


def collect_case(
    case,
    policy,
    reference_model,
    *,
    basket_size=32,
    fast_scores=256,
    proposals=32,
    lp_limit=4,
    geometry_seconds=60.,
    per_call_seconds=1.,
    seed=0,
    proposal_seed=0,
):
    config = GuidedSearchConfig(use_policy=False, use_prediction=False, finalists=6)
    guide = CrossMenuGuide(policy, reference_model, actor_slots=1, config=config)
    guide.annealing = AnnealingConfig(proposals=proposals, lp_trials=lp_limit)
    env = CrossMenuEnvironment(
        case.problem,
        case.initial.layout,
        guide.geometry_config.extend_factor,
        reference_model,
        max_depth=guide.config.max_depth,
        feature_period=guide.geometry_config.steps_per_episode,
    )
    initial = evaluate_node(
        case,
        env,
        guide,
        env.root,
        base_seed=seed,
        geometry_seconds=geometry_seconds,
        per_call_seconds=per_call_seconds,
        lp_limit=lp_limit,
        include_official=False,
    )
    if initial["layout"] is None:
        layout = np.asarray(case.initial.layout, dtype=float)
    else:
        layout = np.asarray(initial["layout"], dtype=float)
    env.set_baseline(layout)
    _, graph = graph_rollout(
        env,
        guide,
        fast_scores,
        np.random.default_rng(seed),
        stochastic=False,
        proposal_seed=proposal_seed,
    )
    nodes = unique_geometries(env)
    basket = mixed_basket(
        nodes,
        None,
        min(basket_size, len(nodes)),
        raw_guard=min(6, basket_size),
        actor_guard=0,
        seed=seed + case.blocks * 1009 + proposal_seed,
    )
    rows = []
    for node, source in basket:
        index = nodes.index(node)
        record = evaluate_node(
            case,
            env,
            guide,
            node,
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
                menu_id=hashlib.sha256(
                    f"tail:{case.group}:{repr(node.topology)}".encode()
                ).hexdigest()[:20],
                group=case.group,
                blocks=case.blocks,
                source="raw_cache_tail",
                parent=hashlib.sha256(repr(node.topology).encode()).hexdigest()[:20],
                features=[float(value) for value in node.actor_features],
                raw_cost=float(node.raw_cost),
                post_sizing_cost=float(record["cost"]),
                origin=node.origin,
                depth=int(node.depth),
                raw_rank=int(index),
                cache_size=len(nodes),
                basket_source=source,
                lp_calls=int(record["new_lp_calls"]),
            )
        )
    return rows, initial, graph
