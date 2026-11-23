"""Pairwise/listwise Actor training from real post-sizing candidate costs."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .labels import make_base_policy


def load_menus(path):
    groups = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            groups.setdefault(
                row["menu_id"],
                dict(
                    menu_id=row["menu_id"],
                    group=row["group"],
                    blocks=int(row["blocks"]),
                    features=[],
                    costs=[],
                ),
            )
            groups[row["menu_id"]]["features"].append(row["features"])
            groups[row["menu_id"]]["costs"].append(row["post_sizing_cost"])
    menus = []
    for value in groups.values():
        if len(value["costs"]) < 2:
            continue
        value["features"] = np.asarray(value["features"], dtype=np.float64)
        value["costs"] = np.asarray(value["costs"], dtype=np.float64)
        if not np.isfinite(value["features"]).all() or not np.isfinite(value["costs"]).all():
            raise ValueError(f"nonfinite ranking labels in {value['menu_id']}")
        menus.append(value)
    if not menus:
        raise ValueError("no usable ranking menus")
    return menus


def actor_scores(policy, features):
    _, scores = policy._network("actor", np.asarray(features, dtype=np.float64))
    return np.asarray(scores, dtype=np.float64)


def menu_regret(policy, menu):
    scores = actor_scores(policy, menu["features"])
    chosen = int(np.argmax(scores))
    return float(menu["costs"][chosen] - menu["costs"].min()), chosen


def evaluate_rankings(policy, menus):
    regrets, ranks, pair_ok, pair_total = [], [], 0, 0
    for menu in menus:
        scores = actor_scores(policy, menu["features"])
        costs = menu["costs"]
        chosen = int(np.argmax(scores))
        regrets.append(float(costs[chosen] - costs.min()))
        selected_rank = int(np.argsort(np.argsort(costs))[chosen])
        ranks.append((selected_rank, len(costs) - 1))
        for i in range(len(costs)):
            for j in range(i + 1, len(costs)):
                if abs(costs[i] - costs[j]) <= 1e-12:
                    continue
                expected = costs[i] < costs[j]
                predicted = scores[i] > scores[j]
                pair_ok += int(expected == predicted)
                pair_total += 1
    weighted_regret = float(
        np.sum([regret * np.exp(menu["blocks"] / 12.) for regret, menu in zip(regrets, menus)])
        / np.sum([np.exp(menu["blocks"] / 12.) for menu in menus])
    )
    return dict(
        menus=len(menus),
        weighted_top1_regret=weighted_regret,
        mean_top1_regret=float(np.mean(regrets)),
        pairwise_accuracy=float(pair_ok / max(1, pair_total)),
        top1_mean_rank=float(np.mean([rank / denominator for rank, denominator in ranks])),
    )


class RankingTrainer:
    def __init__(
        self,
        policy,
        *,
        mode="listwise",
        rate=1e-3,
        temperature=.2,
        seed=0,
        scale_weighting="uniform",
    ):
        if mode not in ("pairwise", "listwise", "both"):
            raise ValueError("mode must be pairwise, listwise, or both")
        if scale_weighting not in ("uniform", "score"):
            raise ValueError("scale_weighting must be uniform or score")
        if rate <= 0 or temperature <= 0:
            raise ValueError("rate and temperature must be positive")
        self.policy = policy
        self.mode = mode
        self.rate = float(rate)
        self.temperature = float(temperature)
        self.scale_weighting = scale_weighting
        self.rng = np.random.default_rng(seed)
        self.m = {name: np.zeros_like(self.policy.parameters[name]) for name in ("actor_w", "actor_b", "actor_out")}
        self.v = {name: np.zeros_like(self.policy.parameters[name]) for name in ("actor_w", "actor_b", "actor_out")}
        self.iteration = 0

    def _backward(self, features, grad_scores):
        p = self.policy.parameters
        hidden, _ = self.policy._network("actor", features)
        gradients = {}
        gradients["actor_out"] = hidden.T @ grad_scores
        back = grad_scores[:, None] * p["actor_out"][None, :] * (1 - hidden**2)
        gradients["actor_w"] = features.T @ back
        gradients["actor_b"] = back.sum(axis=0)
        return gradients

    def _pairwise(self, features, costs):
        scores = actor_scores(self.policy, features)
        gradient = np.zeros_like(scores)
        loss = 0.
        count = 0
        scale = max(float(np.mean(np.abs(costs))), 1e-8)
        for i in range(len(costs)):
            for j in range(i + 1, len(costs)):
                if abs(costs[i] - costs[j]) <= 1e-12:
                    continue
                better = 1. if costs[i] < costs[j] else -1.
                margin = better * (scores[i] - scores[j])
                loss += float(np.logaddexp(0., -margin))
                probability = float(np.exp(-np.logaddexp(0., margin)))
                value = better * probability
                gradient[i] -= value
                gradient[j] += value
                count += 1
        if not count:
            return 0., dict()
        gradient /= count
        return loss / count, self._backward(features, gradient)

    def _listwise(self, features, costs):
        scores = actor_scores(self.policy, features)
        centered = costs - costs.min()
        normalized = centered / max(float(np.mean(np.abs(costs))), 1e-8)
        logits = -normalized / self.temperature
        logits -= logits.max()
        target = np.exp(logits)
        target /= target.sum()
        shifted = scores - scores.max()
        logp = shifted - np.log(np.exp(shifted).sum())
        probability = np.exp(logp)
        loss = -float(target @ logp)
        gradient = probability - target
        return loss, self._backward(features, gradient)

    def _step(self, gradients, *, step_scale=1.):
        norm = np.sqrt(sum(float((gradient * gradient).sum()) for gradient in gradients.values()))
        divisor = max(1., norm / .5)
        for name, gradient in gradients.items():
            gradient = gradient / divisor
            self.m[name] = .9 * self.m[name] + .1 * gradient
            self.v[name] = .999 * self.v[name] + .001 * gradient * gradient
            mhat = self.m[name] / (1 - .9 ** self.iteration)
            vhat = self.v[name] / (1 - .999 ** self.iteration)
            self.policy.parameters[name] -= self.rate * step_scale * mhat / (np.sqrt(vhat) + 1e-8)

    def epoch(self, menus):
        order = self.rng.permutation(len(menus))
        losses = []
        for index in order:
            menu = menus[int(index)]
            features, costs = menu["features"], menu["costs"]
            if self.mode == "pairwise":
                loss, gradients = self._pairwise(features, costs)
            elif self.mode == "listwise":
                loss, gradients = self._listwise(features, costs)
            else:
                pair_loss, pair_gradient = self._pairwise(features, costs)
                list_loss, list_gradient = self._listwise(features, costs)
                loss = pair_loss + list_loss
                gradients = {
                    name: pair_gradient.get(name, 0.) + list_gradient.get(name, 0.)
                    for name in ("actor_w", "actor_b", "actor_out")
                }
            if not gradients or not np.isfinite(loss):
                continue
            self.iteration += 1
            weight = (
                float(np.exp((menu["blocks"] - 120) / 12.))
                if self.scale_weighting == "score"
                else 1.
            )
            self._step(gradients, step_scale=weight)
            losses.append(float(loss))
        return float(np.mean(losses)) if losses else float("nan")
