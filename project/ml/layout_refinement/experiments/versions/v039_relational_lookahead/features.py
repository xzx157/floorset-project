"""State-action features for relational Monte-Carlo lookahead Q learning."""

import numpy as np

from .environment import RELATIONAL_MOVE_FEATURES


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
    "menu_raw_mean_relative_best",
    "menu_raw_std_relative_initial",
    "candidate_advantage_over_menu_mean",
    "depth_fraction",
)

FEATURE_NAMES = tuple(RELATIONAL_MOVE_FEATURES) + CONTEXT_FEATURES


def lookahead_features(
    parent,
    candidates,
    policy,
    *,
    initial_raw,
    best_raw_so_far,
    step,
    steps,
    max_depth,
):
    """Build deployment-safe features before any candidate sizing."""
    if not candidates:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
    if any(node.relation_features is None for node in candidates):
        raise ValueError("candidates must carry relational action features")
    base = np.stack([node.relation_features for node in candidates])
    _, actor_scores = policy._network("actor", base[:, :36])
    raw_costs = np.asarray([node.raw_cost for node in candidates], dtype=np.float64)
    if (raw_costs <= 0).any() or not np.isfinite(raw_costs).all():
        raise ValueError("candidate raw costs must be finite and positive")
    order = np.argsort(raw_costs, kind="stable")
    ranks = np.empty(len(raw_costs), dtype=np.float64)
    ranks[order] = np.arange(len(raw_costs), dtype=np.float64)
    denominator = max(1, len(raw_costs) - 1)
    parent_raw = max(float(parent.raw_cost), 1e-12)
    initial_raw = max(float(initial_raw), 1e-12)
    best_raw = max(float(best_raw_so_far), 1e-12)
    menu_best = float(raw_costs.min())
    menu_mean = float(raw_costs.mean())
    menu_std = float(raw_costs.std())
    context = np.c_[
        np.asarray(actor_scores, dtype=np.float64),
        ranks / denominator,
        np.clip((raw_costs - menu_best) / initial_raw, 0., 10.),
        np.full(len(candidates), np.log(parent_raw / initial_raw)),
        np.log(raw_costs / initial_raw),
        np.clip(np.log(raw_costs / parent_raw), -10., 10.),
        np.full(len(candidates), np.log(best_raw / initial_raw)),
        np.full(len(candidates), float(step) / max(1, steps)),
        np.full(len(candidates), np.clip(np.log(menu_best / parent_raw), -10., 10.)),
        np.clip((raw_costs - menu_mean) / max(menu_best, 1e-12), -10., 10.),
        np.full(len(candidates), menu_std / initial_raw),
        np.clip((menu_mean - raw_costs) / max(menu_mean, 1e-12), -10., 10.),
        np.asarray([node.depth for node in candidates], dtype=np.float64)
        / max(1, int(max_depth)),
    ]
    result = np.c_[base, context]
    if result.shape != (len(candidates), len(FEATURE_NAMES)):
        raise ValueError(
            f"unexpected lookahead feature shape {result.shape}; "
            f"expected {(len(candidates), len(FEATURE_NAMES))}"
        )
    if not np.isfinite(result).all():
        raise ValueError("non-finite lookahead feature")
    return result
