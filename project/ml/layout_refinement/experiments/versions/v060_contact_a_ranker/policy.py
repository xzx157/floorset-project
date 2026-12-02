"""Small action-value rankers for the one-step contact menu."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from ..v059_contact_a_oracle.search import FAMILIES, FEATURES


CAPACITY = ("ridge", "mlp8")


@dataclass(frozen=True)
class Ranker:
    mean: np.ndarray
    scale: np.ndarray
    layers: tuple
    supported: tuple
    threshold: float | None = 0.

    def values(self, values):
        x = np.clip((np.asarray(values) - self.mean) / self.scale, -8., 8.)
        for matrix, bias in self.layers[:-1]:
            x = np.tanh(x @ matrix + bias)
        matrix, bias = self.layers[-1]
        return (x @ matrix + bias)[..., 0]

    def menu_scores(self, row):
        choices = [name for name in row["frontiers"]["root"]["choices"] if name in self.supported]
        if not choices:
            return {}
        features = [row["terminals"][name]["features"] for name in choices]
        return dict(zip(choices, self.values(features).tolist()))

    def choose(self, row):
        if self.threshold is None:
            return "stop"
        scores = self.menu_scores(row)
        if not scores:
            return "stop"
        candidate = min(scores, key=lambda name: (-scores[name], name))
        return candidate if scores[candidate] > self.threshold else "stop"

    def save(self, path):
        params = {}
        for i, (matrix, bias) in enumerate(self.layers):
            params[f"w{i}"], params[f"b{i}"] = matrix, bias
        with path.open("wb") as stream:
            np.savez_compressed(stream, mean=self.mean, scale=self.scale, features=FEATURES,
                                supported=np.asarray(self.supported, dtype=str), layers=len(self.layers),
                                threshold=np.inf if self.threshold is None else self.threshold, **params)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            if tuple(archive["features"]) != FEATURES:
                raise ValueError("invalid contact ranker feature schema")
            layers = tuple((archive[f"w{i}"], archive[f"b{i}"]) for i in range(int(archive["layers"])))
            mean, scale = archive["mean"], archive["scale"]
            supported = tuple(archive["supported"])
            threshold = float(archive["threshold"])
        expected = ((len(FEATURES), 1),) if len(layers) == 1 else ((len(FEATURES), 8), (8, 1))
        if (len(layers) != len(expected) or any(
            w.shape != shape or b.shape != (shape[1],) or not np.isfinite(w).all() or not np.isfinite(b).all()
            for (w, b), shape in zip(layers, expected)
        )):
            raise ValueError("invalid contact ranker layers")
        if (mean.shape != (len(FEATURES),) or scale.shape != mean.shape or not np.isfinite(mean).all()
                or not np.isfinite(scale).all() or (scale <= 0.).any()
                or any(a not in FAMILIES for a in supported)
                or not ((math.isfinite(threshold) and threshold >= 0.) or threshold == np.inf)):
            raise ValueError("invalid contact ranker parameters")
        return cls(mean, scale, layers, supported, None if threshold == np.inf else threshold)


def fit(rows, capacity, seed):
    samples, labels, supported = [], [], set()
    for row in rows:
        terminals = row["terminals"]
        for family in row["frontiers"]["root"]["choices"]:
            alternative = terminals[family]
            samples.append(alternative["features"])
            labels.append(100. * math.log(terminals["stop"]["cost"][0] / alternative["cost"][0]))
            supported.add(family)
    if not samples or capacity not in CAPACITY:
        raise ValueError("fitting requires available contact candidates and a supported capacity")
    x, rewards = np.asarray(samples), np.asarray(labels)
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .005)
    values = np.clip((x - mean) / scale, -8., 8.)
    observed = abs(rewards[abs(rewards) > 1e-7])
    cap = max(1e-6, float(np.quantile(observed, .8))) if len(observed) else 1.
    targets = np.clip(rewards / cap, -1., 1.)
    if capacity == "ridge":
        design = np.column_stack((values, np.ones(len(values))))
        penalty = np.eye(design.shape[1]) * 5.
        penalty[-1, -1] = 0.
        coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
        layers = ((coefficients[:-1, None], coefficients[-1:]),)
    else:
        torch.manual_seed(seed)
        network = nn.Sequential(nn.Linear(len(FEATURES), 8), nn.Tanh(), nn.Linear(8, 1))
        optimizer = torch.optim.AdamW(network.parameters(), lr=.02, weight_decay=.10)
        inputs, outputs = torch.as_tensor(values, dtype=torch.float32), torch.as_tensor(targets, dtype=torch.float32)
        for _ in range(180):
            optimizer.zero_grad()
            loss = nn.functional.smooth_l1_loss(network(inputs).flatten(), outputs)
            loss.backward()
            optimizer.step()
        layers = tuple(
            (module.weight.detach().numpy().T.copy(), module.bias.detach().numpy().copy())
            for module in network if isinstance(module, nn.Linear)
        )
    model = Ranker(mean, scale, layers, tuple(name for name in FAMILIES if name in supported))
    counts = {
        "pairs": len(samples), "positive_pairs": int((rewards > 1e-7).sum()),
        "negative_pairs": int((rewards < -1e-7).sum()),
        "params": sum(matrix.size + bias.size for matrix, bias in layers),
        "supported": list(model.supported), "target_cap_percent": cap,
    }
    return model, counts
