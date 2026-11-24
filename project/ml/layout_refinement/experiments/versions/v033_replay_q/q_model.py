"""Replay candidate-Q model and Bellman training."""

from collections import deque
import json
from pathlib import Path

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


class _QNetwork(nn.Module if nn is not None else object):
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


def load_transitions(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            rows.append(json.loads(line))
    if not rows:
        raise ValueError("no trajectory transitions")
    return rows


class CandidateQ:
    format = "candidate_q_replay/v1"

    def __init__(self, network, mean, scale, metadata):
        if torch is None:
            raise RuntimeError("PyTorch is required for candidate Q learning")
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
            raise ValueError("invalid candidate Q normalization")

    @classmethod
    def fit(
        cls,
        training,
        validation,
        *,
        hidden=64,
        epochs=80,
        learning_rate=1e-3,
        discount=.95,
        replay_size=20000,
        batch_size=64,
        target_sync=10,
        seed=20261231,
    ):
        if torch is None:
            raise RuntimeError("PyTorch is required for candidate Q learning")
        if not training or not validation or hidden < 4:
            raise ValueError("invalid candidate Q data or configuration")
        torch.manual_seed(seed)
        all_features = np.concatenate([
            np.asarray(row["features"], dtype=np.float64)
            for row in training
        ])
        mean = all_features.mean(axis=0)
        scale = all_features.std(axis=0)
        scale[scale < 1e-8] = 1.
        network = _QNetwork(all_features.shape[1], hidden)
        target = _QNetwork(all_features.shape[1], hidden)
        target.load_state_dict(network.state_dict())
        target.eval()
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        rng = np.random.default_rng(seed)
        replay = deque(maxlen=replay_size)
        prepared = []
        for row in training:
            prepared.append(
                dict(
                    row=row,
                    features=(np.asarray(row["features"], dtype=np.float64) - mean) / scale,
                    next_features=(
                        (np.asarray(row["next_features"], dtype=np.float64) - mean) / scale
                        if row["next_features"] else np.empty((0, len(mean)))
                    ),
                )
            )
        history, best_loss, best_state = [], -float("inf"), None
        for epoch in range(1, epochs + 1):
            network.train()
            if len(replay) < len(prepared):
                replay.extend(prepared)
            batch = [replay[int(i)] for i in rng.integers(len(replay), size=min(batch_size, len(replay)))]
            chosen_losses, ranking_loss = [], torch.zeros((), dtype=torch.float32)
            for item in batch:
                row = item["row"]
                features = torch.as_tensor(item["features"], dtype=torch.float32)
                scores = network(features)
                chosen = int(row["chosen"])
                with torch.no_grad():
                    if row["done"] or len(item["next_features"]) == 0:
                        bootstrap = 0.
                    else:
                        next_value = target(
                            torch.as_tensor(item["next_features"], dtype=torch.float32)
                        )
                        bootstrap = float(torch.max(next_value))
                    target_value = float(row["reward"]) + discount * bootstrap
                chosen_losses.append(
                    torch.nn.functional.smooth_l1_loss(
                        scores[chosen],
                        torch.tensor(target_value, dtype=torch.float32),
                    )
                )
                rewards = torch.as_tensor(row["menu_rewards"], dtype=torch.float32)
                valid = rewards > -99.
                if int(valid.sum()) > 1:
                    valid_scores = scores[valid]
                    valid_rewards = rewards[valid]
                    better = valid_rewards.unsqueeze(1) > valid_rewards.unsqueeze(0)
                    if bool(better.any()):
                        score_gap = valid_scores.unsqueeze(1) - valid_scores.unsqueeze(0)
                        ranking_loss = ranking_loss + torch.nn.functional.softplus(
                            -score_gap
                        ).masked_select(better).mean()
            loss = torch.stack(chosen_losses).mean() + .1 * ranking_loss / len(batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5.)
            optimizer.step()
            if epoch % target_sync == 0:
                target.load_state_dict(network.state_dict())
            if epoch == 1 or epoch % 5 == 0:
                metrics = evaluate_q(network, validation, mean, scale)
                history.append(dict(epoch=epoch, loss=float(loss.detach()), validation=metrics))
                if metrics["mean_chosen_reward"] > best_loss:
                    best_loss = metrics["mean_chosen_reward"]
                    best_state = {
                        name: value.detach().cpu().clone()
                        for name, value in network.state_dict().items()
                    }
                if epoch % 10 == 0:
                    print(json.dumps(history[-1], allow_nan=False), flush=True)
        if best_state is None:
            raise RuntimeError("candidate Q training produced no checkpoint")
        network.load_state_dict(best_state)
        network.eval()
        metadata = dict(
            role="candidate_q",
            best_epoch=max(history, key=lambda item: item["validation"]["mean_chosen_reward"])["epoch"],
            best_reward=best_loss,
            discount=discount,
            replay_size=replay_size,
            batch_size=batch_size,
            target_sync=target_sync,
            history=history,
        )
        return cls(network, mean, scale, metadata)

    def score(self, features):
        value = np.atleast_2d(np.asarray(features, dtype=np.float64))
        if value.shape[1] != len(self.mean):
            raise ValueError("candidate Q feature schema mismatch")
        normalized = (value - self.mean) / self.scale
        with torch.no_grad():
            scores = self.network(torch.as_tensor(normalized, dtype=torch.float32))
        return scores.cpu().numpy().astype(np.float64)

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise ValueError("refusing to overwrite candidate Q model")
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
        data = torch.load(path, map_location="cpu", weights_only=False)
        if data.get("format") != cls.format:
            raise ValueError("expected a v033 candidate Q model")
        network = _QNetwork(
            len(data["mean"]),
            hidden=len(data["state_dict"]["layers.0.weight"]),
        )
        network.load_state_dict(data["state_dict"])
        network.eval()
        return cls(network, data["mean"], data["scale"], data["metadata"])


def evaluate_q(network, rows, mean, scale):
    chosen_rewards = []
    with torch.no_grad():
        for row in rows:
            features = (np.asarray(row["features"], dtype=np.float64) - mean) / scale
            scores = network(torch.as_tensor(features, dtype=torch.float32)).cpu().numpy()
            chosen = int(np.argmax(scores))
            chosen_rewards.append(float(row["menu_rewards"][chosen]))
    return dict(
        transitions=len(rows),
        mean_chosen_reward=float(np.mean(chosen_rewards)),
        positive_fraction=float(np.mean(np.asarray(chosen_rewards) > 0)),
    )
