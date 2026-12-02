"""Residual topology ranker trained against final v020-geometry cost."""

from dataclasses import asdict, dataclass
import json
import numpy as np
from scipy.stats import spearmanr
import torch
from torch import nn

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    score_total,
)

from .collection import FEATURE_NAMES, RAW_COST_INDEX


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 160
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    residual_penalty: float = 10.
    hidden: int = 64
    seed: int = 0

    def __post_init__(self):
        if min(self.epochs, self.hidden) < 1 or self.learning_rate <= 0 or self.residual_penalty < 0:
            raise ValueError("invalid ranker training configuration")


class TopologyRanker(nn.Module):
    def __init__(self, mean, scale, raw_mean, raw_scale, hidden=64):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer("raw_mean", torch.as_tensor(raw_mean, dtype=torch.float32))
        self.register_buffer("raw_scale", torch.as_tensor(raw_scale, dtype=torch.float32))
        features = len(FEATURE_NAMES)
        self.net = nn.Sequential(
            nn.Linear(features, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, features):
        normalized = ((features - self.mean) / self.scale).clamp(-8., 8.)
        residual = self.net(normalized)[:, 0]
        raw = (features[:, RAW_COST_INDEX] - self.raw_mean) / self.raw_scale
        return raw + residual, residual

    @torch.inference_mode()
    def rank(self, features):
        scores, _ = self(torch.as_tensor(features, dtype=torch.float32))
        return scores.numpy()

    def save(self, path, metadata):
        torch.save({
            "features": FEATURE_NAMES,
            "weights": self.state_dict(),
            "metadata": metadata,
        }, path)

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["features"] != FEATURE_NAMES:
            raise ValueError("incompatible topology ranker feature schema")
        weights = checkpoint["weights"]
        model = cls(
            weights["mean"].numpy(),
            weights["scale"].numpy(),
            weights["raw_mean"].numpy(),
            weights["raw_scale"].numpy(),
            hidden=weights["net.0.weight"].shape[0],
        )
        model.load_state_dict(weights)
        model.eval()
        return model, checkpoint["metadata"]


class LinearResidualRanker:
    """Small-data baseline: raw log-cost plus a regularized linear correction."""

    def __init__(self, mean, scale, raw_mean, raw_scale, weights):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)
        self.raw_mean = float(raw_mean)
        self.raw_scale = float(raw_scale)
        self.weights = np.asarray(weights, dtype=np.float32)

    def rank(self, features):
        values = (np.asarray(features, dtype=np.float32) - self.mean) / self.scale
        raw = (np.asarray(features, dtype=np.float32)[:, RAW_COST_INDEX] - self.raw_mean) / self.raw_scale
        return raw + values @ self.weights

    def save(self, path, metadata):
        with path.open("xb") as stream:
            np.savez_compressed(
                stream,
                features=np.asarray(FEATURE_NAMES),
                mean=self.mean,
                scale=self.scale,
                raw_mean=np.asarray(self.raw_mean),
                raw_scale=np.asarray(self.raw_scale),
                weights=self.weights,
                metadata=np.asarray(json.dumps(metadata)),
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            if tuple(archive["features"]) != FEATURE_NAMES:
                raise ValueError("incompatible linear topology ranker schema")
            metadata = json.loads(str(archive["metadata"]))
            return cls(
                archive["mean"],
                archive["scale"],
                float(archive["raw_mean"]),
                float(archive["raw_scale"]),
                archive["weights"],
            ), metadata


class BenefitGate:
    """Predict whether a candidate's A cost beats the root topology's A cost."""

    def __init__(self, mean, scale, weights, bias):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)
        self.weights = np.asarray(weights, dtype=np.float32)
        self.bias = float(bias)

    @staticmethod
    def encode(features, root_index):
        values = np.asarray(features, dtype=np.float32)
        return values - values[root_index]

    def logits(self, features, root_index):
        values = (self.encode(features, root_index) - self.mean) / self.scale
        return values @ self.weights + self.bias

    def save(self, path, metadata):
        with path.open("xb") as stream:
            np.savez_compressed(
                stream,
                features=np.asarray(FEATURE_NAMES),
                mean=self.mean,
                scale=self.scale,
                weights=self.weights,
                bias=np.asarray(self.bias),
                metadata=np.asarray(json.dumps(metadata)),
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            if tuple(archive["features"]) != FEATURE_NAMES:
                raise ValueError("incompatible topology benefit-gate schema")
            metadata = json.loads(str(archive["metadata"]))
            return cls(
                archive["mean"],
                archive["scale"],
                archive["weights"],
                float(archive["bias"]),
            ), metadata


def make_model(groups, config):
    features = np.concatenate([group.features for group in groups])
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-4)
    raw = features[:, RAW_COST_INDEX]
    model = TopologyRanker(
        mean,
        scale,
        float(raw.mean()),
        float(max(raw.std(), 1e-4)),
        hidden=config.hidden,
    )
    return model


def pairwise_loss(scores, costs):
    better, worse = np.triu_indices(len(costs), 1)
    keep = np.abs(costs[better] - costs[worse]) > 1e-12
    if not keep.any():
        return None
    better, worse = better[keep], worse[keep]
    low = costs[better] < costs[worse]
    first = np.where(low, better, worse)
    second = np.where(low, worse, better)
    return torch.nn.functional.softplus(scores[second] - scores[first]).mean()


def fit(groups, config):
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    model = make_model(groups, config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        losses = []
        for index in rng.permutation(len(groups)):
            group = groups[int(index)]
            features = torch.as_tensor(group.features, dtype=torch.float32)
            scores, residual = model(features)
            loss = pairwise_loss(scores, group.costs)
            if loss is None:
                continue
            loss = loss + config.residual_penalty * residual.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        if epoch == 1 or epoch % 20 == 0 or epoch == config.epochs:
            record = {
                "epoch": epoch,
                "loss": float(np.mean(losses)) if losses else None,
            }
            history.append(record)
            print(record, flush=True)
    model.eval()
    return model, history


def fit_linear(groups, *, epochs=400, learning_rate=.03, l2=.1, seed=0):
    features = np.concatenate([group.features for group in groups])
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-4)
    raw = features[:, RAW_COST_INDEX]
    raw_mean, raw_scale = float(raw.mean()), float(max(raw.std(), 1e-4))
    normalized = torch.as_tensor((features - mean) / scale, dtype=torch.float32)
    offsets = np.cumsum([0] + [len(group.costs) for group in groups])
    weights = torch.zeros(len(FEATURE_NAMES), requires_grad=True)
    optimizer = torch.optim.Adam([weights], lr=learning_rate)
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(1, epochs + 1):
        losses = []
        for index in rng.permutation(len(groups)):
            group = groups[int(index)]
            start, stop = int(offsets[index]), int(offsets[index + 1])
            rows = normalized[start:stop]
            raw_score = (rows[:, RAW_COST_INDEX] - raw_mean) / raw_scale
            scores = raw_score + rows @ weights
            loss = pairwise_loss(scores, group.costs)
            if loss is None:
                continue
            loss = loss + l2 * weights.square().sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            history.append({
                "epoch": epoch,
                "loss": float(np.mean(losses)) if losses else None,
            })
    model = LinearResidualRanker(
        mean,
        scale,
        raw_mean,
        raw_scale,
        weights.detach().numpy(),
    )
    return model, history


def fit_gate(groups, *, epochs=600, learning_rate=.03, l2=.1, seed=0):
    rows = []
    labels = []
    for group in groups:
        encoded = BenefitGate.encode(group.features, group.root_index)
        root_cost = group.costs[group.root_index]
        for index in range(len(group.costs)):
            if index == group.root_index:
                continue
            rows.append(encoded[index])
            labels.append(float(group.costs[index] < root_cost - 1e-10))
    features = np.asarray(rows, dtype=np.float32)
    target = torch.as_tensor(labels, dtype=torch.float32)
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-4)
    normalized = torch.as_tensor((features - mean) / scale, dtype=torch.float32)
    weights = torch.zeros(features.shape[1], requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    positive = max(1., float(len(labels) - sum(labels)))
    negative = max(1., float(sum(labels)))
    positive_weight = float(np.clip(negative / positive, .25, 8.))
    loss_function = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight))
    optimizer = torch.optim.Adam([weights, bias], lr=learning_rate)
    history = []
    for epoch in range(1, epochs + 1):
        logits = normalized @ weights + bias[0]
        loss = loss_function(logits, target) + l2 * weights.square().sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 100 == 0 or epoch == epochs:
            history.append({"epoch": epoch, "loss": float(loss.detach())})
    return BenefitGate(
        mean,
        scale,
        weights.detach().numpy(),
        float(bias.detach()),
    ), history


def evaluate_gate(model, groups, thresholds=(0., .25, .5, .75, 1., 1.5, 2.)):
    rows = []
    for group in groups:
        logits = model.logits(group.features, group.root_index)
        candidates = np.arange(len(group.costs))
        candidates = candidates != group.root_index
        best = int(np.argmax(np.where(candidates, logits, -np.inf)))
        row = {
            "group": group.group,
            "blocks": group.blocks,
            "direct": float(group.costs[group.root_index]),
            "raw_best": float(group.costs[int(np.argmin(group.raw_costs))]),
            "oracle": float(group.costs.min()),
            "best_logit": float(logits[best]),
        }
        for threshold in thresholds:
            selected = best if row["best_logit"] >= threshold else group.root_index
            row[f"gate_{threshold}"] = float(group.costs[selected])
        rows.append(row)
    labels = ("direct", "raw_best", "oracle", *(f"gate_{x}" for x in thresholds))
    summary = {}
    for label in labels:
        summary[label] = dict(
            weighted_cost=score_total(
                [{"blocks": row["blocks"], "value": row[label]} for row in rows],
                "value",
            ),
            mean_cost=float(np.mean([row[label] for row in rows])),
        )
        if label.startswith("gate_"):
            delta = np.asarray([row[label] - row["direct"] for row in rows])
            summary[label]["wins_ties_losses_vs_direct"] = [
                int((delta < -1e-8).sum()),
                int((abs(delta) <= 1e-8).sum()),
                int((delta > 1e-8).sum()),
            ]
    return dict(summary=summary, rows=rows)


def _pair_accuracy(scores, costs):
    better, worse = np.triu_indices(len(costs), 1)
    keep = np.abs(costs[better] - costs[worse]) > 1e-12
    if not keep.any():
        return None
    expected = costs[better[keep]] < costs[worse[keep]]
    predicted = scores[better[keep]] < scores[worse[keep]]
    return float((expected == predicted).mean())


def evaluate(model, groups, topk=(1, 2, 4)):
    rows = []
    pair_accuracies = []
    correlations = []
    top1_regrets = []
    weighted_regrets = []
    for group in groups:
        scores = model.rank(group.features)
        order = np.argsort(scores, kind="stable")
        raw_order = np.argsort(group.raw_costs, kind="stable")
        best = float(group.costs.min())
        chosen = int(order[0])
        chosen_cost = float(group.costs[chosen])
        root_score = float(scores[group.root_index])
        safe_choice = (
            chosen
            if chosen != group.root_index and scores[chosen] < root_score
            else group.root_index
        )
        raw_cost = float(group.costs[int(raw_order[0])])
        direct_cost = float(group.costs[group.root_index])
        row = {
            "group": group.group,
            "blocks": group.blocks,
            "candidates": len(group.costs),
            "direct": direct_cost,
            "raw_best": raw_cost,
            "ranker_top1": chosen_cost,
            "ranker_top1_root_safe": float(group.costs[safe_choice]),
            "oracle": best,
            "ranker_rank": int(np.argsort(np.argsort(group.costs))[chosen]),
        }
        for k in topk:
            selected = order[:min(k, len(order))]
            row[f"ranker_top{k}"] = float(group.costs[selected].min())
            root_selected = list(dict.fromkeys([*selected.tolist(), group.root_index]))
            row[f"root_plus_ranker_top{k}"] = float(group.costs[root_selected].min())
        rows.append(row)
        pair = _pair_accuracy(scores, group.costs)
        if pair is not None:
            pair_accuracies.append(pair)
        if np.ptp(scores) > 1e-12 and np.ptp(group.costs) > 1e-12:
            correlation = float(spearmanr(scores, group.costs).statistic)
            if np.isfinite(correlation):
                correlations.append(correlation)
        top1_regrets.append(chosen_cost - best)
        weighted_regrets.append((chosen_cost - best) * np.exp(group.blocks / 12.))

    labels = (
        "direct",
        "raw_best",
        "ranker_top1",
        "ranker_top1_root_safe",
        *(f"ranker_top{k}" for k in topk),
        *(f"root_plus_ranker_top{k}" for k in topk),
        "oracle",
    )
    summary = {}
    for label in dict.fromkeys(labels):
        summary[label] = dict(
            weighted_cost=score_total(
                [{"blocks": row["blocks"], "value": row[label]} for row in rows],
                "value",
            ),
            mean_cost=float(np.mean([row[label] for row in rows])),
        )
    for label in (
        "raw_best",
        "ranker_top1",
        "ranker_top1_root_safe",
        *(f"ranker_top{k}" for k in topk),
        *(f"root_plus_ranker_top{k}" for k in topk),
    ):
        delta = np.asarray([row[label] - row["direct"] for row in rows])
        summary[label]["wins_ties_losses_vs_direct"] = [
            int((delta < -1e-8).sum()),
            int((abs(delta) <= 1e-8).sum()),
            int((delta > 1e-8).sum()),
        ]
    weights = np.asarray([np.exp(group.blocks / 12.) for group in groups])
    metrics = dict(
        groups=len(groups),
        candidates=sum(len(group.costs) for group in groups),
        comparable_groups=len(correlations),
        pairwise_accuracy=(float(np.mean(pair_accuracies)) if pair_accuracies else None),
        spearman=(float(np.mean(correlations)) if correlations else None),
        weighted_top1_regret=float(np.average(top1_regrets, weights=weights)),
        mean_top1_regret=float(np.mean(top1_regrets)),
    )
    return dict(metrics=metrics, summary=summary, rows=rows)
