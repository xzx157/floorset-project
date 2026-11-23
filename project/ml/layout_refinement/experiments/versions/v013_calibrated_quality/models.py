"""Small ridge/random Fourier regressors, fitted only on training problems."""

import json
from pathlib import Path
import numpy as np


class Regressor:
    format = "layout_quality_regression/v1"

    def __init__(self, names, mean, scale, projection, phase, center, coefficients, intercept, metadata):
        self.names = tuple(names)
        self.mean, self.scale = np.asarray(mean), np.asarray(scale)
        self.projection, self.phase = np.asarray(projection), np.asarray(phase)
        self.center, self.coefficients = np.asarray(center), np.asarray(coefficients)
        self.intercept, self.metadata = np.asarray(intercept), dict(metadata)
        d, r = len(self.names), len(self.phase)
        if (self.mean.shape != (d,) or self.scale.shape != (d,) or (self.scale <= 0).any()
                or self.projection.shape != (d, r) or self.center.shape != (d + r,)
                or self.coefficients.shape != (d + r, len(self.intercept))
                or not all(np.isfinite(v).all() for v in (self.mean, self.scale, self.projection,
                             self.phase, self.center, self.coefficients, self.intercept))):
            raise ValueError("invalid quality regression dimensions or parameters")

    def map(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[1] != len(self.names) or not np.isfinite(x).all():
            raise ValueError("quality observation schema/nonfinite mismatch")
        z = np.clip((x - self.mean) / self.scale, -8., 8.)
        return np.c_[z, np.cos(z @ self.projection + self.phase)] - self.center

    def predict(self, x):
        return self.intercept + self.map(x) @ self.coefficients

    @classmethod
    def fit(cls, x, y, names, *, ridge=.01, random_features=64, seed=20261124, metadata=None):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        if (x.ndim != 2 or x.shape[1] != len(names) or len(x) != len(y) or len(x) < 2
                or not np.isfinite(x).all() or not np.isfinite(y).all() or ridge <= 0):
            raise ValueError("invalid training arrays or ridge")
        mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .01)
        rng = np.random.default_rng(seed)
        projection = rng.normal(size=(x.shape[1], random_features)) / np.sqrt(x.shape[1])
        phase = rng.uniform(0, 2 * np.pi, size=random_features)
        z = np.clip((x - mean) / scale, -8., 8.)
        phi = np.c_[z, np.cos(z @ projection + phase)]
        center, intercept = phi.mean(axis=0), y.mean(axis=0)
        phi -= center
        coefficients = np.linalg.solve(phi.T @ phi + ridge * len(x) * np.eye(phi.shape[1]),
                                       phi.T @ (y - intercept))
        return cls(names, mean, scale, projection, phase, center, coefficients, intercept, metadata or {})

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise ValueError("refusing to overwrite trained quality model")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez_compressed(stream, format=self.format, names=self.names, mean=self.mean, scale=self.scale,
                                projection=self.projection, phase=self.phase, center=self.center,
                                coefficients=self.coefficients, intercept=self.intercept,
                                metadata=json.dumps(self.metadata, sort_keys=True))

    @classmethod
    def load(cls, path, names, role):
        with np.load(path, allow_pickle=False) as data:
            if str(data["format"]) != cls.format or tuple(data["names"].tolist()) != tuple(names):
                raise ValueError("incompatible quality model format or feature schema")
            metadata = json.loads(str(data["metadata"]))
            if metadata.get("role") != role or metadata.get("training_split") != "training":
                raise ValueError("quality model role or training split mismatch")
            return cls(names, *(data[k].copy() for k in ("mean", "scale", "projection", "phase", "center",
                                                        "coefficients", "intercept")), metadata)


def grouped_fit(x, y, groups, names, metadata):
    """Select ridge on held-out training problems, then refit all training rows."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    if len(unique) < 5:
        raise ValueError("need at least five independent training groups")
    rng = np.random.default_rng(20261124)
    held = rng.choice(unique, max(1, len(unique) // 5), replace=False)
    validation = np.isin(groups, held)
    trials = []
    for ridge in (.0001, .001, .01, .1):
        model = Regressor.fit(x[~validation], y[~validation], names, ridge=ridge)
        error = float(np.mean((model.predict(x[validation]) - y[validation]) ** 2))
        trials.append(dict(ridge=ridge, mean_square_error=error))
    ridge = min(trials, key=lambda v: v["mean_square_error"])["ridge"]
    selected = Regressor.fit(x[~validation], y[~validation], names, ridge=ridge)
    residual = selected.predict(x[validation]) - y[validation]
    evidence = dict(selection="grouped holdout within training only", groups=len(unique),
                    heldout_groups=held.tolist(), training_rows=int((~validation).sum()),
                    heldout_rows=int(validation.sum()), trials=trials, selected_ridge=ridge,
                    heldout_rmse=np.sqrt((residual ** 2).mean(axis=0)).tolist())
    model = Regressor.fit(x, y, names, ridge=ridge, metadata=dict(metadata, fit=evidence))
    return model, evidence
