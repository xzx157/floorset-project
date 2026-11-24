"""Deployment-safe state-action features for replay candidate Q learning."""

import numpy as np


CONTEXT_FEATURES = (
    "actor_score",
    "menu_raw_rank_fraction",
    "menu_raw_gap",
    "parent_raw_relative_initial",
    "candidate_raw_relative_initial",
    "candidate_raw_relative_parent",
    "best_raw_so_far_relative_initial",
    "search_progress",
    "menu_best_raw_relative_parent",
)


def candidate_context(
    parent,
    candidates,
    policy,
    *,
    initial_raw,
    best_raw_so_far,
    step,
    steps,
):
    if not candidates:
        return np.empty((0, len(policy.parameters["actor_w"]) + len(CONTEXT_FEATURES)), dtype=float)
    base = np.stack([node.actor_features for node in candidates])
    _, actor_scores = policy._network("actor", base)
    raw_costs = np.asarray([node.raw_cost for node in candidates], dtype=float)
    order = np.argsort(raw_costs, kind="stable")
    ranks = np.empty(len(raw_costs), dtype=float)
    ranks[order] = np.arange(len(raw_costs), dtype=float)
    denominator = max(1, len(raw_costs) - 1)
    parent_raw = float(parent.raw_cost)
    initial_raw = max(float(initial_raw), 1e-8)
    best_raw = max(float(best_raw_so_far), 1e-8)
    menu_best = float(raw_costs.min())
    context = np.c_[
        np.asarray(actor_scores, dtype=float),
        ranks / denominator,
        np.clip((raw_costs - menu_best) / initial_raw, 0., 10.),
        np.full(len(candidates), np.log(parent_raw / initial_raw)),
        np.log(np.maximum(raw_costs, 1e-10) / initial_raw),
        np.clip(np.log(np.maximum(raw_costs, 1e-10) / max(parent_raw, 1e-10)), -10., 10.),
        np.full(len(candidates), np.log(best_raw / initial_raw)),
        np.full(len(candidates), float(step) / max(1, steps)),
        np.full(
            len(candidates),
            float(np.clip(np.log(menu_best / max(parent_raw, 1e-10)), -10., 10.)),
        ),
    ]
    return np.c_[base, context]
