"""Fitted axis action values with symmetric horizontal and vertical features."""

import numpy as np

from .search import ACTIONS, FEATURES


class AxisPolicy:
    def __init__(self, mean, scale, coefficients):
        self.mean, self.scale, self.coefficients = mean, scale, coefficients

    @staticmethod
    def encode(features, actions):
        action_axis = actions % 2
        rows = np.arange(len(actions))
        common = features[:, :10].copy()
        common[:, 3] *= 1 - 2 * action_axis
        axis_features = features[:, 10:20].reshape(-1, 2, 5)
        tried = features[:, 20:].reshape(-1, 3, 2)
        return np.column_stack((common, axis_features[rows, action_axis],
                                axis_features[rows, 1 - action_axis],
                                tried[rows, :, action_axis], tried[rows, :, 1 - action_axis]))

    def design(self, features, actions):
        values = (self.encode(features, actions) - self.mean) / self.scale
        return np.column_stack((np.ones(len(values)), np.clip(values, -8., 8.)))

    def values(self, features):
        actions = np.tile(np.arange(len(ACTIONS)), len(features))
        matrix = self.design(np.repeat(features, len(ACTIONS), axis=0), actions)
        scores = np.sum(matrix * self.coefficients[actions // 2], axis=1)
        return scores.reshape(-1, len(ACTIONS))

    def choose(self, features, mask):
        values = self.values(features[None, :])[0]
        return int(np.argmax(np.where(mask, values, -np.inf)))

    def save(self, path):
        with path.open("xb") as stream:
            np.savez_compressed(stream, features=np.asarray(FEATURES), actions=np.asarray(ACTIONS),
                                mean=self.mean, scale=self.scale, coefficients=self.coefficients)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            if tuple(archive["features"]) != FEATURES or tuple(archive["actions"]) != ACTIONS:
                raise ValueError("incompatible axis policy schema")
            arrays = tuple(archive[key] for key in ("mean", "scale", "coefficients"))
        mean, scale, weights = arrays
        if (mean.shape != (len(FEATURES),) or scale.shape != mean.shape
                or weights.shape != (3, len(FEATURES) + 1)
                or (scale <= 0).any() or not all(np.isfinite(array).all() for array in arrays)):
            raise ValueError("malformed axis policy parameters")
        return cls(*arrays)
