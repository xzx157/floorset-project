"""Small fitted Q model shared across expansion actions."""

import numpy as np

from .search import ACTIONS, FEATURES


class DispatchPolicy:
    def __init__(self, mean, scale, weights, supported):
        self.mean, self.scale, self.weights = mean, scale, weights
        self.supported = supported

    def design(self, features, actions):
        values = np.clip((features - self.mean) / self.scale, -8., 8.)
        return np.column_stack((np.ones(len(values)), values, np.eye(len(ACTIONS))[actions]))

    def values(self, features):
        actions = np.tile(np.arange(len(ACTIONS)), np.prod(features.shape[:-2], dtype=int))
        design = self.design(features.reshape(-1, len(FEATURES)), actions)
        return (design @ self.weights).reshape(features.shape[:-1])

    def choose(self, features, mask):
        eligible = mask & self.supported
        if not eligible.any():
            raise ValueError("no available trained topology action")
        return int(np.argmax(np.where(eligible, self.values(features), -np.inf)))

    def save(self, path):
        with path.open("xb") as stream:
            np.savez_compressed(stream, features=np.asarray(FEATURES), actions=np.asarray(ACTIONS),
                                mean=self.mean, scale=self.scale, weights=self.weights,
                                supported=self.supported)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            if tuple(archive["features"]) != FEATURES or tuple(archive["actions"]) != ACTIONS:
                raise ValueError("incompatible topology Q checkpoint")
            mean, scale, weights, supported = (
                archive[name] for name in ("mean", "scale", "weights", "supported")
            )
        if (mean.shape != (len(FEATURES),) or scale.shape != mean.shape
                or weights.shape != (1 + len(FEATURES) + len(ACTIONS),)
                or supported.shape != (len(ACTIONS),) or supported.dtype != bool or not supported[0]
                or (scale <= 0.).any() or not all(np.isfinite(x).all() for x in (mean, scale, weights))):
            raise ValueError("invalid topology Q coefficients")
        return cls(mean, scale, weights, supported)


def fit(batch, iterations, discount):
    features, actions, rewards, following, eligible = batch
    mean = features.mean(axis=0)
    scale = features.std(axis=0).clip(.005)
    supported = np.bincount(actions, minlength=len(ACTIONS)) > 0
    policy = DispatchPolicy(mean, scale, np.zeros(1 + len(FEATURES) + len(ACTIONS)), supported)
    eligible = eligible & supported
    design = policy.design(features, actions)
    regularizer = np.eye(design.shape[1]) * 5.
    regularizer[0, 0] = .05
    system = design.T @ design + regularizer
    trace = []
    for step in range(iterations):
        continuation = np.where(eligible, policy.values(following), -np.inf).max(axis=1)
        continuation = np.where(eligible.any(axis=1), continuation, 0.)
        targets = rewards + discount * continuation
        policy.weights = np.linalg.solve(system, design.T @ targets)
        trace.append({"iteration": step + 1, "fit_mae": float(abs(design @ policy.weights - targets).mean())})
        if not step:
            myopic = DispatchPolicy(mean, scale, policy.weights.copy(), supported)
    return policy, myopic, trace
