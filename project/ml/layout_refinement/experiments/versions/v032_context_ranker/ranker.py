"""Context-aware neural candidate ranking for local topology search."""

import json
from pathlib import Path

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised only in minimal deployments
    torch = None
    nn = None

from project.ml.layout_refinement.experiments.versions.v029_tail_supervision.tail_value import (
    group_features,
)


class _Network(nn.Module if nn is not None else object):
    def __init__(self, inputs, hidden=64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(inputs, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, value):
        return self.layers(value).squeeze(-1)


class ContextRanker:
    format = "context_candidate_ranker/v1"

    def __init__(self, network, mean, scale, metadata):
        if torch is None or nn is None:
            raise RuntimeError("PyTorch is required for the context candidate ranker")
        self.network = network
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.metadata = dict(metadata)
        if (
            self.mean.shape != self.scale.shape
            or self.mean.ndim != 1
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.scale).all()
            or (self.scale <= 0).any()
        ):
            raise ValueError("invalid context ranker normalization")

    @classmethod
    def fit(
        cls,
        training,
        validation,
        policy,
        *,
        hidden=64,
        epochs=160,
        learning_rate=1e-3,
        temperature=.2,
        hard_weight=2.,
        tail_weight=3.,
        seed=20261224,
    ):
        if torch is None:
            raise RuntimeError("PyTorch is required for the context candidate ranker")
        if not training or not validation or hidden < 4 or epochs < 1:
            raise ValueError("invalid context ranker data or configuration")
        torch.manual_seed(seed)
        matrices = [group_features(group, policy) for group in training]
        combined = np.concatenate(matrices)
        mean = combined.mean(axis=0)
        scale = combined.std(axis=0)
        scale[scale < 1e-8] = 1.
        train_groups = []
        for group, matrix in zip(training, matrices):
            costs = np.asarray(group["costs"], dtype=np.float64)
            raw_costs = np.asarray(group["raw_costs"], dtype=np.float64)
            raw_ranks = np.asarray(group["raw_ranks"], dtype=np.int64)
            left, right = np.triu_indices(len(costs), k=1)
            unequal = np.abs(costs[left] - costs[right]) > 1e-12
            left, right = left[unequal], right[unequal]
            better = np.where(costs[left] < costs[right], 1., -1.)
            hard = better != np.where(raw_costs[left] < raw_costs[right], 1., -1.)
            winner = np.where(better > 0, left, right)
            weights = 1. + hard_weight * hard
            weights = weights + tail_weight * (
                hard & (raw_ranks[winner] >= 6)
            )
            train_groups.append(
                dict(
                    features=(matrix - mean) / scale,
                    costs=costs,
                    pair_left=left,
                    pair_right=right,
                    pair_better=better,
                    pair_weight=weights,
                )
            )
        validation_matrices = [
            (group_features(group, policy) - mean) / scale
            for group in validation
        ]
        network = _Network(combined.shape[1], hidden)
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        rng = np.random.default_rng(seed)
        history = []
        best_score, best_epoch, best_state = float("inf"), 0, None
        for epoch in range(1, epochs + 1):
            network.train()
            order = rng.permutation(len(train_groups))
            losses = []
            for batch_start in range(0, len(order), 16):
                batch = [train_groups[int(index)] for index in order[batch_start:batch_start + 16]]
                loss_value = 0.
                for group in batch:
                    features = torch.as_tensor(group["features"], dtype=torch.float32)
                    scores = network(features)
                    costs = group["costs"]
                    if not len(group["pair_left"]):
                        continue
                    left = torch.as_tensor(group["pair_left"], dtype=torch.long)
                    right = torch.as_tensor(group["pair_right"], dtype=torch.long)
                    better = torch.as_tensor(group["pair_better"], dtype=torch.float32)
                    pair_weight = torch.as_tensor(group["pair_weight"], dtype=torch.float32)
                    pair_loss = torch.nn.functional.softplus(
                        -better * (scores[left] - scores[right])
                    )
                    loss_value = loss_value + torch.sum(
                        pair_weight * pair_loss
                    ) / torch.sum(pair_weight)
                    centered = costs - costs.min()
                    normalized = centered / max(float(np.mean(np.abs(costs))), 1e-8)
                    target = np.exp(-normalized / temperature)
                    target /= target.sum()
                    log_probability = torch.log_softmax(scores, dim=0)
                    loss_value = loss_value + torch.sum(
                        torch.as_tensor(target, dtype=torch.float32)
                        * log_probability
                    ) * -1.
                if not isinstance(loss_value, torch.Tensor):
                    continue
                optimizer.zero_grad()
                (loss_value / max(1, len(batch))).backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 5.)
                optimizer.step()
                losses.append(float(loss_value.detach()) / max(1, len(batch)))
            metrics = evaluate_neural_groups(network, validation, validation_matrices)
            score = (
                metrics["weighted_top1_regret"]
                + (1. - metrics["pairwise_accuracy"])
                + .25 * (1. - metrics["top6_recall"])
            )
            history.append(dict(epoch=epoch, loss=float(np.mean(losses)) if losses else float("nan"), validation=metrics, score=score))
            if score < best_score:
                best_score, best_epoch = float(score), epoch
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in network.state_dict().items()
                }
            if epoch % 20 == 0 or epoch == 1:
                print(json.dumps(history[-1], allow_nan=False), flush=True)
        if best_state is None:
            raise RuntimeError("context ranker produced no finite checkpoint")
        network.load_state_dict(best_state)
        network.eval()
        metadata = dict(
            role="tail_recovery",
            model_kind="context_mlp",
            best_epoch=best_epoch,
            best_score=best_score,
            history=history,
        )
        return cls(network, mean, scale, metadata)

    def score(self, features):
        if self.network.training:
            self.network.eval()
        value = np.atleast_2d(np.asarray(features, dtype=np.float64))
        if value.shape[1] != len(self.mean):
            raise ValueError("context ranker feature schema mismatch")
        normalized = (value - self.mean) / self.scale
        with torch.no_grad():
            scores = self.network(torch.as_tensor(normalized, dtype=torch.float32))
        return scores.cpu().numpy().astype(np.float64)

    def evaluate(self, groups, policy):
        matrices = [
            (group_features(group, policy) - self.mean) / self.scale
            for group in groups
        ]
        return evaluate_neural_groups(self.network, groups, matrices)

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise ValueError("refusing to overwrite context ranker")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                format=self.format,
                state_dict=self.network.state_dict(),
                mean=self.mean,
                scale=self.scale,
                metadata=self.metadata,
            ),
            path,
        )

    @classmethod
    def load(cls, path):
        if torch is None:
            raise RuntimeError("PyTorch is required for the context candidate ranker")
        data = torch.load(path, map_location="cpu", weights_only=False)
        if data.get("format") != cls.format:
            raise ValueError("expected a v032 context ranker")
        mean, scale = data["mean"], data["scale"]
        network = _Network(len(mean), hidden=len(data["state_dict"]["layers.0.weight"]))
        network.load_state_dict(data["state_dict"])
        network.eval()
        return cls(network, mean, scale, data["metadata"])


def evaluate_neural_groups(network, groups, matrices):
    scores = []
    with torch.no_grad():
        for matrix in matrices:
            scores.append(
                network(torch.as_tensor(matrix, dtype=torch.float32)).cpu().numpy()
            )
    # Reuse established metric code without pretending the MLP is a Policy.
    regrets, ranks, pair_ok, pair_total, recalls = [], [], 0, 0, []
    for group, score in zip(groups, scores):
        costs = group["costs"]
        chosen = int(np.argmax(score))
        regrets.append(float(costs[chosen] - costs.min()))
        ranks.append((int(np.argsort(np.argsort(costs))[chosen]), len(costs) - 1))
        top = np.argsort(-score, kind="stable")[:6]
        recalls.append(float(np.any(costs[top] <= costs.min() + 1e-12)))
        for i in range(len(costs)):
            for j in range(i + 1, len(costs)):
                if abs(costs[i] - costs[j]) <= 1e-12:
                    continue
                pair_ok += int((costs[i] < costs[j]) == (score[i] > score[j]))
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
        top6_recall=float(np.mean(recalls)),
    )
