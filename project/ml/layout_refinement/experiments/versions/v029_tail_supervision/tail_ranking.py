"""Tail-weighted pairwise ranking for raw-cache candidates."""

import json
from pathlib import Path

import numpy as np

from project.ml.layout_refinement.experiments.versions.v023_rank_supervised_actor_ppo.ranking import (
    RankingTrainer,
    actor_scores,
)
from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.cross_ranking import (
    evaluate_groups,
)


def load_tail_groups(paths):
    """Load one ranking group per original case, retaining full-cache raw rank."""
    groups, seen = {}, set()
    for path in paths:
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = (
                    row["group"],
                    row["parent"],
                    tuple(row["features"]),
                    row["raw_cost"],
                    row["post_sizing_cost"],
                )
                if key in seen:
                    continue
                seen.add(key)
                value = groups.setdefault(
                    row["group"],
                    dict(
                        group=row["group"],
                        menu_id="tail:" + row["group"],
                        blocks=int(row["blocks"]),
                        features=[],
                        costs=[],
                        raw_costs=[],
                        raw_ranks=[],
                        cache_sizes=[],
                        depths=[],
                        origins=[],
                    ),
                )
                value["features"].append(row["features"])
                value["costs"].append(row["post_sizing_cost"])
                value["raw_costs"].append(row["raw_cost"])
                value["raw_ranks"].append(row.get("raw_rank", -1))
                value["cache_sizes"].append(row.get("cache_size", -1))
                value["depths"].append(row.get("depth", 0))
                value["origins"].append(row.get("origin", "unknown"))
    result = []
    for value in groups.values():
        if len(value["costs"]) < 2:
            continue
        value["features"] = np.asarray(value["features"], dtype=np.float64)
        value["costs"] = np.asarray(value["costs"], dtype=np.float64)
        value["raw_costs"] = np.asarray(value["raw_costs"], dtype=np.float64)
        fallback = np.argsort(np.argsort(value["raw_costs"], kind="stable"), kind="stable")
        ranks = np.asarray(value["raw_ranks"], dtype=np.int64)
        ranks[ranks < 0] = fallback[ranks < 0]
        value["raw_ranks"] = ranks
        value["cache_sizes"] = np.asarray(value["cache_sizes"], dtype=np.int64)
        value["cache_sizes"][value["cache_sizes"] < 1] = max(1, int(ranks.max()) + 1)
        value["depths"] = np.asarray(value["depths"], dtype=np.int64)
        value["origins"] = tuple(value["origins"])
        for name in ("features", "costs", "raw_costs"):
            if not np.isfinite(value[name]).all():
                raise ValueError(f"nonfinite {name} in {value['group']}")
        result.append(value)
    if not result:
        raise ValueError("no usable tail ranking groups")
    return result


def evaluate_tail_groups(policy, groups, *, top_k=6):
    metrics = evaluate_groups(policy, groups)
    recalls, top_costs = [], []
    for group in groups:
        scores = actor_scores(policy, group["features"])
        chosen = np.argsort(-scores, kind="stable")
        recalls.append(
            float(np.any(group["costs"][chosen[:top_k]] <= group["costs"].min() + 1e-12))
        )
        top_costs.append(float(np.min(group["costs"][chosen[:top_k]])))
    metrics["top6_recall"] = float(np.mean(recalls))
    metrics["top6_mean_best_cost"] = float(np.mean(top_costs))
    return metrics


class TailRankingTrainer(RankingTrainer):
    """Pairwise loss that upweights disagreements with the raw proxy."""

    def __init__(
        self,
        policy,
        *,
        mode="both",
        rate=5e-4,
        temperature=.2,
        seed=0,
        scale_weighting="uniform",
        hard_weight=3.,
        tail_weight=4.,
        tail_start=6,
    ):
        super().__init__(
            policy,
            mode=mode,
            rate=rate,
            temperature=temperature,
            seed=seed,
            scale_weighting=scale_weighting,
        )
        if min(hard_weight, tail_weight) < 0 or tail_start < 0:
            raise ValueError("tail weights and start must be nonnegative")
        self.hard_weight = float(hard_weight)
        self.tail_weight = float(tail_weight)
        self.tail_start = int(tail_start)

    def _pairwise_tail(self, group):
        features = group["features"]
        costs = group["costs"]
        raw_costs = group["raw_costs"]
        raw_ranks = group["raw_ranks"]
        scores = actor_scores(self.policy, features)
        gradient = np.zeros_like(scores)
        loss, weight_total = 0., 0.
        for i in range(len(costs)):
            for j in range(i + 1, len(costs)):
                if abs(costs[i] - costs[j]) <= 1e-12:
                    continue
                better = 1. if costs[i] < costs[j] else -1.
                raw_better = 1. if raw_costs[i] < raw_costs[j] else -1.
                hard = better != raw_better
                winner = i if better > 0 else j
                tail_winner = bool(raw_ranks[winner] >= self.tail_start)
                weight = 1.
                if hard:
                    weight += self.hard_weight
                if hard and tail_winner:
                    weight += self.tail_weight
                margin = better * (scores[i] - scores[j])
                loss += weight * float(np.logaddexp(0., -margin))
                probability = float(np.exp(-np.logaddexp(0., margin)))
                value = weight * better * probability
                gradient[i] -= value
                gradient[j] += value
                weight_total += weight
        if not weight_total:
            return 0., {}
        gradient /= weight_total
        return loss / weight_total, self._backward(features, gradient)

    def epoch(self, groups):
        order = self.rng.permutation(len(groups))
        losses = []
        for index in order:
            group = groups[int(index)]
            if self.mode == "pairwise":
                loss, gradients = self._pairwise_tail(group)
            elif self.mode == "listwise":
                loss, gradients = self._listwise(group["features"], group["costs"])
            else:
                pair_loss, pair_gradient = self._pairwise_tail(group)
                list_loss, list_gradient = self._listwise(group["features"], group["costs"])
                loss = pair_loss + list_loss
                gradients = {
                    name: pair_gradient.get(name, 0.) + list_gradient.get(name, 0.)
                    for name in ("actor_w", "actor_b", "actor_out")
                }
            if not gradients or not np.isfinite(loss):
                continue
            self.iteration += 1
            weight = (
                float(np.exp((group["blocks"] - 120) / 12.))
                if self.scale_weighting == "score"
                else 1.
            )
            self._step(gradients, step_scale=weight)
            losses.append(float(loss))
        return float(np.mean(losses)) if losses else float("nan")
