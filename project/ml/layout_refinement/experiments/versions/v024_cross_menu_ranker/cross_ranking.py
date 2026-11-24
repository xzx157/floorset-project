"""Group candidate labels by original case for cross-menu quality ranking."""

import json
from pathlib import Path

import numpy as np

from project.ml.layout_refinement.experiments.versions.v023_rank_supervised_actor_ppo.ranking import (
    RankingTrainer,
    actor_scores,
)


def load_groups(path):
    groups = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            value = groups.setdefault(
                row["group"],
                dict(
                    group=row["group"],
                    menu_id="cross:" + row["group"],
                    blocks=int(row["blocks"]),
                    features=[],
                    costs=[],
                    menu_ids=[],
                ),
            )
            value["features"].append(row["features"])
            value["costs"].append(row["post_sizing_cost"])
            value["menu_ids"].append(row["menu_id"])
    result = []
    for value in groups.values():
        if len(value["costs"]) < 2:
            continue
        value["features"] = np.asarray(value["features"], dtype=np.float64)
        value["costs"] = np.asarray(value["costs"], dtype=np.float64)
        if not np.isfinite(value["features"]).all() or not np.isfinite(value["costs"]).all():
            raise ValueError(f"nonfinite cross-menu labels in {value['group']}")
        result.append(value)
    if not result:
        raise ValueError("no usable cross-menu groups")
    return result


def evaluate_groups(policy, groups):
    regrets, ranks, pair_ok, pair_total = [], [], 0, 0
    for group in groups:
        scores = actor_scores(policy, group["features"])
        costs = group["costs"]
        chosen = int(np.argmax(scores))
        regrets.append(float(costs[chosen] - costs.min()))
        ranks.append((int(np.argsort(np.argsort(costs))[chosen]), len(costs) - 1))
        for i in range(len(costs)):
            for j in range(i + 1, len(costs)):
                if abs(costs[i] - costs[j]) <= 1e-12:
                    continue
                pair_ok += int((costs[i] < costs[j]) == (scores[i] > scores[j]))
                pair_total += 1
    weighted = float(
        np.sum([regret * np.exp(group["blocks"] / 12.) for regret, group in zip(regrets, groups)])
        / np.sum([np.exp(group["blocks"] / 12.) for group in groups])
    )
    return dict(
        groups=len(groups),
        weighted_top1_regret=weighted,
        mean_top1_regret=float(np.mean(regrets)),
        pairwise_accuracy=float(pair_ok / max(1, pair_total)),
        top1_mean_rank=float(np.mean([rank / denominator for rank, denominator in ranks])),
    )


__all__ = ["RankingTrainer", "evaluate_groups", "load_groups"]
