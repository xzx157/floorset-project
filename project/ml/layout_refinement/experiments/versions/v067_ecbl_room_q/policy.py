"""Finite-horizon fitted Q for probing a fixed menu without replacement."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


SCHEMA = "ecbl_room_q/v1"
DISCOUNT = .90
FAILURE_COST = .01  # percentage points, in the same units as 100 * (1 - bound)
RIDGE = 5.


def _design(z):
    """An action, the other available actions, and their interactions."""
    n = len(z)
    others = (z.sum(axis=0) - z) / max(1, n - 1)
    return np.column_stack((z, np.abs(z), others, z * others,
                            np.full(n, np.log(n)), np.ones(n)))


def _continuation(z, weights):
    """For every failed probe j, max Q over actions i still in the new menu."""
    n, d = z.shape
    # Entry (i, j) gives the contribution of alternative j to action i.
    # Removing j changes both the mean of the alternatives and the menu size.
    local, absolute, other, cross = weights[:-2].reshape(4, d)
    values = z @ local + np.abs(z) @ absolute + weights[-2] * np.log(n - 1) + weights[-1]
    pair = (other + z * cross) @ z.T
    np.fill_diagonal(pair, 0.)
    scores = values[:, None] + (pair.sum(axis=1, keepdims=True) - pair) / max(1, n - 2)
    np.fill_diagonal(scores, -np.inf)
    return scores.max(axis=0)


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


@dataclass(frozen=True)
class Policy:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    @property
    def budget(self):
        return len(self.weights)

    def choose(self, X, available, remaining):
        """Return an absolute menu row. The caller stops on the first success."""
        if not _integer(remaining) or not 0 <= remaining <= self.budget:
            raise ValueError("remaining probes outside trained budget")
        X = np.asarray(X, dtype=np.float64)
        available = np.asarray(available)
        if (X.ndim != 2 or X.shape[1] != self.mean.size or
                available.shape != (len(X),) or available.dtype != bool):
            raise ValueError("incompatible action features or availability mask")
        indices = np.flatnonzero(available)
        if not remaining or not len(indices):
            return -1
        z = X[indices]
        if not np.isfinite(z).all():
            raise ValueError("nonfinite action features")
        if len(indices) == 1:
            return int(indices[0])
        z = np.clip((z - self.mean) / self.scale, -5., 5.)
        values = _design(z) @ self.weights[remaining - 1]
        return int(indices[np.argmax(values)])

    def save(self, path):
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, schema=SCHEMA, budget=self.budget, mean=self.mean,
                                scale=self.scale, weights=self.weights)

    @classmethod
    def load(cls, path, budget=None):
        with np.load(path, allow_pickle=False) as data:
            if (set(data.files) != {"schema", "budget", "mean", "scale", "weights"}
                    or data["schema"].item() != SCHEMA):
                raise ValueError("incompatible ECBL room Q schema")
            count = data["budget"].item()
            mean, scale, weights = (data[key] for key in ("mean", "scale", "weights"))
        if (not _integer(count) or count < 1 or (budget is not None and count != budget)
                or mean.ndim != 1 or not mean.size or scale.shape != mean.shape
                or weights.shape != (count, 4 * mean.size + 2)
                or not all(x.dtype == np.float64 and np.isfinite(x).all()
                           for x in (mean, scale, weights)) or (scale <= 0.).any()):
            raise ValueError("invalid ECBL room Q coefficients or budget")
        return cls(mean, scale, weights)


def fit(episodes, budget, seed):
    """Fit one head per horizon on complete menus and sampled failure prefixes.

    Each training menu contains input-only features and a measured gain per
    probe. Any positive gain terminates the episode. New menus are formed only
    by removing failures, so the surviving probes retain the same outcomes.
    """
    if not _integer(budget) or budget < 1:
        raise ValueError("expected a positive integer probe budget")
    budget = int(budget)
    menus = []
    for X, gains in episodes:
        X, gains = np.asarray(X, dtype=np.float64), np.asarray(gains, dtype=np.float64)
        if (X.ndim != 2 or not X.shape[1] or gains.shape != (len(X),)
                or not np.isfinite(X).all() or not np.isfinite(gains).all()
                or (gains < 0.).any() or (menus and X.shape[1] != menus[0][0].shape[1])):
            raise ValueError("expected finite menu features and nonnegative probe gains")
        if len(X):
            menus.append((X, gains))
    if not menus:
        raise ValueError("no action menus to fit")

    rng = np.random.default_rng(seed)
    features = np.vstack([X for X, _ in menus])
    mean, scale = features.mean(axis=0), features.std(axis=0).clip(.005)
    replay = [(np.clip((X - mean) / scale, -5., 5.), g, rng.permutation(np.flatnonzero(g == 0.)))
              for X, g in menus]
    upper = max(g.max() for _, g in menus)
    lower = 0.
    heads, trace = [], []
    for remaining in range(1, budget + 1):
        designs, targets = [], []
        backups = 0
        for z, g, failures in replay:
            # Retain the full menu for shorter-budget starts as well as the
            # state reached after a random feasible sequence of failed probes.
            depth = budget - remaining
            states = [(z, g)]
            if 0 < depth <= len(failures) and depth < len(z):
                keep = np.ones(len(z), dtype=bool)
                keep[failures[:depth]] = False
                states.append((z[keep], g[keep]))
            for active, gains in states:
                failed = gains == 0.
                target = np.where(failed, -FAILURE_COST, gains)
                if remaining > 1 and len(active) > 1 and failed.any():
                    future = np.clip(_continuation(active, heads[-1]), lower, upper)
                    target[failed] += DISCOUNT * future[failed]
                    backups += int(failed.sum())
                designs.append(_design(active))
                targets.append(target)
        design, target = np.vstack(designs), np.concatenate(targets)
        system = design.T @ design
        system.flat[::len(system) + 1] += RIDGE
        system[-1, -1] -= RIDGE  # leave the intercept unpenalized
        head = np.linalg.solve(system, design.T @ target)
        heads.append(head)
        lower = -FAILURE_COST + DISCOUNT * lower
        trace.append(dict(remaining=remaining, transitions=len(target), backups=backups,
                          fit_mae=float(np.mean(np.abs(design @ head - target)))))
    stats = dict(schema=SCHEMA, seed=int(seed), budget=budget, discount=DISCOUNT,
                 failure_cost=FAILURE_COST, ridge=RIDGE, menus=len(menus), actions=len(features),
                 features=mean.size, successes=sum(int((g > 0.).sum()) for _, g in menus),
                 trace=trace)
    return Policy(mean, scale, np.stack(heads)), stats
