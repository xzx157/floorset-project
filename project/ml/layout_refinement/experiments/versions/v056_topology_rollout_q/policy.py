"""Predict the terminal Cost advantage of expanding the shallower parent."""

from dataclasses import dataclass
import math

import numpy as np

from ..v055_topology_a_q.search import ACTIONS, FEATURES


RAW = ACTIONS.index("raw")
BREADTH = ACTIONS.index("breadth")
LOCAL = FEATURES.index("parent_gap")
PAIR_FEATURES = (
    *FEATURES,
    *(f"delta_{name}" for name in FEATURES[LOCAL:]),
    *(f"size_delta_{name}" for name in FEATURES[LOCAL:]),
    *(f"remaining_delta_{name}" for name in FEATURES[LOCAL:]),
)


def pair_features(menu):
    raw, breadth = menu[RAW], menu[BREADTH]
    delta = breadth[LOCAL:] - raw[LOCAL:]
    blocks, remaining = raw[:2]
    return np.concatenate((raw, delta, blocks * delta, remaining * delta))


@dataclass(frozen=True)
class RolloutPolicy:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    margin: float | None = 0.

    def advantages(self, pairs):
        values = np.clip((np.asarray(pairs) - self.mean) / self.scale, -8., 8.)
        return self.coefficients[0] + values @ self.coefficients[1:]

    def prefers_breadth(self, pair):
        return self.margin is not None and self.advantages(pair) > self.margin

    def choose(self, menu, mask):
        if mask[BREADTH] and self.prefers_breadth(pair_features(menu)):
            return BREADTH
        return RAW

    def save(self, path):
        margin = np.inf if self.margin is None else self.margin
        with path.open("wb") as stream:
            np.savez_compressed(stream, features=PAIR_FEATURES, mean=self.mean, scale=self.scale,
                                coefficients=self.coefficients, margin=margin)

    @classmethod
    def load(cls, path):
        width = len(PAIR_FEATURES)
        with np.load(path, allow_pickle=False) as data:
            if tuple(data["features"]) != PAIR_FEATURES:
                raise ValueError("incompatible topology rollout Q features")
            mean, scale, coefficients = (data[key] for key in ("mean", "scale", "coefficients"))
            margin = float(data["margin"])
        for array, size in ((mean, width), (scale, width), (coefficients, width + 1)):
            if array.shape != (size,) or not np.isfinite(array).all():
                raise ValueError("invalid topology rollout Q coefficients")
        if (scale <= 0.).any() or not ((math.isfinite(margin) and margin >= 0.) or margin == np.inf):
            raise ValueError("invalid topology rollout Q scale or margin")
        return cls(mean, scale, coefficients, None if margin == np.inf else margin)


def fit(pairs, advantages):
    mean = pairs.mean(axis=0)
    scale = pairs.std(axis=0).clip(.005)
    design = np.column_stack((np.ones(len(pairs)), np.clip((pairs - mean) / scale, -8., 8.)))
    observed = np.abs(advantages[np.abs(advantages) > 1e-7])
    cap = float(np.quantile(observed, .8)) if observed.size else 0.
    targets = np.clip(advantages, -cap, cap)
    penalty = np.eye(design.shape[1]) * 8.
    penalty[0, 0] = 0.
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
    return RolloutPolicy(mean, scale, coefficients), cap
