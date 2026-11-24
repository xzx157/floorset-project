"""Collect actual post-sizing local-search trajectories for Q learning."""

import math

import numpy as np

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    evaluate_node,
)
from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.environment import (
    CrossMenuEnvironment,
)

from .features import candidate_context


def _menu(env, policy, parent, args, best_raw, step, proposals):
    nodes, _ = env.candidates(
        parent,
        args.menu_size,
        args.guided_swaps,
        16384,
        256,
        proposals,
        lambda: False,
    )
    features = candidate_context(
        parent,
        nodes,
        policy,
        initial_raw=env.root.raw_cost,
        best_raw_so_far=best_raw,
        step=step,
        steps=args.steps,
    )
    return nodes, features


def collect_episode(case, policy, reference_model, args, *, seed):
    env = CrossMenuEnvironment(
        case.problem,
        case.initial.layout,
        args.extend_factor,
        reference_model,
        max_depth=args.max_depth,
        feature_period=args.steps_per_episode,
    )
    initial = evaluate_node(
        case,
        env,
        args._guide,
        env.root,
        base_seed=seed,
        geometry_seconds=args.geometry_seconds,
        per_call_seconds=args.per_lp_seconds,
        lp_limit=4,
        include_official=False,
    )
    if initial["layout"] is None or not math.isfinite(initial["cost"]):
        raise RuntimeError(f"initial topology failed in {case.group}")
    current, current_cost = env.root, float(initial["cost"])
    best_cost = current_cost
    best_raw = env.root.raw_cost
    proposals = np.random.default_rng(seed)
    rng = np.random.default_rng(seed + 104729)
    nodes, features = _menu(env, policy, current, args, best_raw, 0, proposals)
    transitions = []
    lp_calls = initial["new_lp_calls"]
    for step in range(args.steps):
        if not nodes:
            break
        records = [
            evaluate_node(
                case,
                env,
                args._guide,
                node,
                base_seed=seed + step + 1,
                geometry_seconds=args.geometry_seconds,
                per_call_seconds=args.per_lp_seconds,
                lp_limit=4,
                include_official=False,
            )
            for node in nodes
        ]
        lp_calls += sum(record["new_lp_calls"] for record in records)
        valid = [
            index for index, record in enumerate(records)
            if record["layout"] is not None and math.isfinite(record["cost"])
        ]
        if not valid:
            break
        costs = np.asarray([
            records[index]["cost"] if index in valid else 1e9
            for index in range(len(records))
        ])
        if rng.random() < args.epsilon:
            chosen = int(valid[int(rng.integers(len(valid)))])
        else:
            chosen = min(valid, key=lambda index: costs[index])
        chosen_cost = float(costs[chosen])
        reward = float(100. * math.log(max(current_cost, 1e-8) / max(chosen_cost, 1e-8)))
        done = step == args.steps - 1
        next_nodes, next_features = ([], np.empty((0, features.shape[1])))
        if not done:
            next_nodes, next_features = _menu(
                env,
                policy,
                nodes[chosen],
                args,
                min(best_raw, nodes[chosen].raw_cost),
                step + 1,
                proposals,
            )
        menu_rewards = [
            float(100. * math.log(max(current_cost, 1e-8) / max(cost, 1e-8)))
            if math.isfinite(cost) and cost < 1e8 else -100.
            for cost in costs
        ]
        transitions.append(
            dict(
                group=case.group,
                blocks=case.blocks,
                step=step,
                features=features.tolist(),
                costs=costs.tolist(),
                menu_rewards=menu_rewards,
                chosen=chosen,
                reward=reward,
                current_cost=current_cost,
                next_features=next_features.tolist(),
                done=done,
                chosen_raw_cost=float(nodes[chosen].raw_cost),
                chosen_depth=int(nodes[chosen].depth),
                chosen_origin=nodes[chosen].origin,
            )
        )
        current, current_cost = nodes[chosen], chosen_cost
        best_cost = min(best_cost, current_cost)
        best_raw = min(best_raw, current.raw_cost)
        nodes, features = next_nodes, next_features
    return transitions, dict(
        group=case.group,
        blocks=case.blocks,
        initial_cost=float(initial["cost"]),
        final_cost=float(current_cost),
        best_cost=float(best_cost),
        lp_calls=int(lp_calls),
        steps=len(transitions),
    )
