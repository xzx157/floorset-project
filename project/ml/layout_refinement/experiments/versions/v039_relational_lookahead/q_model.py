"""Small ensemble Q model for future raw-search potential."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class _QNetwork(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(inputs, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, value):
        return self.layers(value).squeeze(-1)


class LookaheadQ:
    """Predict future best raw improvement from a candidate state."""

    format = "relational_lookahead_q/v1"

    def __init__(self, networks, mean, scale, target_mean, target_scale, metadata):
        if not networks:
            raise ValueError("at least one Q network is required")
        self.networks = list(networks)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.target_mean = float(target_mean)
        self.target_scale = float(target_scale)
        self.metadata = dict(metadata)
        if (
            self.mean.ndim != 1
            or self.mean.shape != self.scale.shape
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.scale).all()
            or (self.scale <= 0).any()
            or not np.isfinite(self.target_mean)
            or not np.isfinite(self.target_scale)
            or self.target_scale <= 0
        ):
            raise ValueError("invalid Q normalization")

    @classmethod
    def fit(
        cls,
        training,
        validation,
        *,
        hidden=64,
        ensemble=3,
        epochs=120,
        batch_size=128,
        learning_rate=8e-4,
        ranking_weight=.15,
        seed=20261250,
    ):
        if not training or not validation:
            raise ValueError("training and validation rows are required")
        if hidden < 8 or ensemble < 1 or epochs < 1 or batch_size < 1:
            raise ValueError("invalid Q training configuration")
        all_features = np.concatenate(
            [np.asarray(row["features"], dtype=np.float64) for row in training],
            axis=0,
        )
        mean = all_features.mean(axis=0)
        scale = all_features.std(axis=0)
        scale[scale < 1e-8] = 1.
        targets = np.asarray([row["target"] for row in training], dtype=np.float64)
        target_mean = float(targets.mean())
        target_scale = float(targets.std())
        if target_scale < 1e-8:
            target_scale = 1.
        prepared = []
        for row in training:
            features = np.asarray(row["features"], dtype=np.float64)
            prepared.append(
                dict(
                    features=(features - mean) / scale,
                    chosen=int(row["chosen"]),
                    target=(float(row["target"]) - target_mean) / target_scale,
                    menu_rewards=np.asarray(row["menu_rewards"], dtype=np.float64),
                )
            )
        networks, histories = [], []
        for member in range(ensemble):
            member_seed = int(seed + 1009 * member)
            torch.manual_seed(member_seed)
            rng = np.random.default_rng(member_seed)
            network = _QNetwork(all_features.shape[1], hidden)
            optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=1e-4)
            best_score = -np.inf
            best_state = None
            history = []
            for epoch in range(1, epochs + 1):
                network.train()
                indices = rng.permutation(len(prepared))
                losses = []
                for start in range(0, len(indices), batch_size):
                    batch = [prepared[int(index)] for index in indices[start:start + batch_size]]
                    x, rewards, valid, chosen, target = _batch(batch)
                    scores = network(x)
                    chosen_loss = nn.functional.smooth_l1_loss(
                        scores[torch.arange(len(batch)), chosen],
                        target,
                    )
                    better = (
                        rewards.unsqueeze(2) > rewards.unsqueeze(1) + 1e-8
                    ) & valid.unsqueeze(1) & valid.unsqueeze(2)
                    if bool(better.any()):
                        gaps = scores.unsqueeze(2) - scores.unsqueeze(1)
                        ranking_loss = nn.functional.softplus(-gaps)[better].mean()
                    else:
                        ranking_loss = torch.zeros((), dtype=torch.float32)
                    loss = chosen_loss + ranking_weight * ranking_loss
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(network.parameters(), 5.)
                    optimizer.step()
                    losses.append(float(loss.detach()))
                if epoch == 1 or epoch % 10 == 0:
                    metrics = evaluate_networks(
                        [network], validation, mean, scale, target_mean, target_scale
                    )
                    history.append(dict(epoch=epoch, loss=float(np.mean(losses)), **metrics))
                    if metrics["mean_selected_target"] > best_score:
                        best_score = metrics["mean_selected_target"]
                        best_state = {
                            name: value.detach().cpu().clone()
                            for name, value in network.state_dict().items()
                        }
            if best_state is None:
                raise RuntimeError("Q training produced no checkpoint")
            network.load_state_dict(best_state)
            network.eval()
            networks.append(network)
            histories.append(history)
        metrics = evaluate_networks(
            networks, validation, mean, scale, target_mean, target_scale
        )
        metadata = dict(
            role="relational_future_raw_q",
            ensemble=ensemble,
            hidden=hidden,
            epochs=epochs,
            ranking_weight=ranking_weight,
            training_rows=len(training),
            validation_rows=len(validation),
            validation=metrics,
            history=histories,
        )
        return cls(
            networks,
            mean,
            scale,
            target_mean,
            target_scale,
            metadata,
        )

    def score(self, features):
        value = np.atleast_2d(np.asarray(features, dtype=np.float64))
        if value.shape[1] != len(self.mean):
            raise ValueError(
                f"Q feature width {value.shape[1]} does not match {len(self.mean)}"
            )
        normalized = (value - self.mean) / self.scale
        rows = []
        with torch.no_grad():
            tensor = torch.as_tensor(normalized, dtype=torch.float32)
            for network in self.networks:
                rows.append(network(tensor).cpu().numpy())
        values = np.stack(rows) * self.target_scale + self.target_mean
        return values.mean(axis=0), values.std(axis=0)

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise ValueError("refusing to overwrite lookahead Q checkpoint")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                format=self.format,
                state_dicts=[network.state_dict() for network in self.networks],
                hidden=len(self.networks[0].layers[0].weight),
                mean=self.mean,
                scale=self.scale,
                target_mean=self.target_mean,
                target_scale=self.target_scale,
                metadata=self.metadata,
            ),
            path,
        )

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=False)
        if data.get("format") != cls.format:
            raise ValueError("expected relational_lookahead_q/v1")
        hidden = int(data["hidden"])
        inputs = len(data["mean"])
        networks = []
        for state in data["state_dicts"]:
            network = _QNetwork(inputs, hidden)
            network.load_state_dict(state)
            network.eval()
            networks.append(network)
        return cls(
            networks,
            data["mean"],
            data["scale"],
            data["target_mean"],
            data["target_scale"],
            data["metadata"],
        )


def evaluate_networks(networks, rows, mean, scale, target_mean, target_scale):
    selected, oracle, behavior, raw_greedy, actor_greedy = [], [], [], [], []
    from .features import FEATURE_NAMES

    actor_index = FEATURE_NAMES.index("actor_score")
    raw_rank_index = FEATURE_NAMES.index("menu_raw_rank_fraction")
    with torch.no_grad():
        for row in rows:
            features = (np.asarray(row["features"], dtype=np.float64) - mean) / scale
            scores = []
            tensor = torch.as_tensor(features, dtype=torch.float32)
            for network in networks:
                scores.append(network(tensor).cpu().numpy())
            values = np.stack(scores).mean(axis=0) * target_scale + target_mean
            targets = np.asarray(row["menu_targets"], dtype=np.float64)
            selected.append(float(targets[int(np.argmax(values))]))
            oracle.append(float(targets.max()))
            behavior.append(float(targets[int(row["chosen"])]))
            raw_features = np.asarray(row["features"], dtype=np.float64)
            raw_greedy.append(
                float(targets[int(np.argmin(raw_features[:, raw_rank_index]))])
            )
            actor_greedy.append(float(targets[int(np.argmax(raw_features[:, actor_index]))]))
    return dict(
        transitions=len(rows),
        mean_selected_target=float(np.mean(selected)),
        mean_menu_oracle=float(np.mean(oracle)),
        mean_behavior_target=float(np.mean(behavior)),
        mean_raw_greedy_target=float(np.mean(raw_greedy)),
        mean_actor_greedy_target=float(np.mean(actor_greedy)),
        oracle_fraction=float(np.mean(np.asarray(selected) >= np.asarray(oracle) - 1e-9)),
        win_fraction_vs_raw_greedy=float(
            np.mean(np.asarray(selected) > np.asarray(raw_greedy) + 1e-9)
        ),
    )


def _batch(batch):
    width = max(len(item["menu_rewards"]) for item in batch)
    feature_width = len(batch[0]["features"][0])
    x = np.zeros((len(batch), width, feature_width), dtype=np.float32)
    rewards = np.full((len(batch), width), -1e9, dtype=np.float32)
    valid = np.zeros((len(batch), width), dtype=bool)
    chosen = np.asarray([item["chosen"] for item in batch], dtype=np.int64)
    target = np.asarray([item["target"] for item in batch], dtype=np.float32)
    for row, item in enumerate(batch):
        count = len(item["menu_rewards"])
        x[row, :count] = item["features"]
        rewards[row, :count] = item["menu_rewards"]
        valid[row, :count] = item["menu_rewards"] > -1e8
    return (
        torch.as_tensor(x),
        torch.as_tensor(rewards),
        torch.as_tensor(valid),
        torch.as_tensor(chosen),
        torch.as_tensor(target),
    )


def load_rows(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"no rows in {path}")
    return rows
