"""Bootstrap random-threshold trees; predictions cannot extrapolate target values."""

import json
from pathlib import Path
import numpy as np


class Forest:
    format = "layout_quality_forest/v1"

    def __init__(self, names, feature, threshold, left, right, values, metadata):
        self.names, self.metadata = tuple(names), dict(metadata)
        self.feature, self.threshold = np.asarray(feature, dtype=int), np.asarray(threshold)
        self.left, self.right = np.asarray(left, dtype=int), np.asarray(right, dtype=int)
        self.values = np.asarray(values)
        shape = self.feature.shape
        if (len(shape) != 2 or min(shape) < 1 or self.threshold.shape != shape
                or self.left.shape != shape or self.right.shape != shape or self.values.shape != (*shape, 3)
                or (self.feature < -1).any() or (self.feature >= len(names)).any()
                or (self.left < 0).any() or (self.left >= shape[1]).any()
                or (self.right < 0).any() or (self.right >= shape[1]).any()
                or not np.isfinite(self.threshold).all() or not np.isfinite(self.values).all()):
            raise ValueError("invalid quality forest arrays")

    @classmethod
    def fit(cls, x, y, names, *, max_depth=4, min_leaf=8, trees=64, metadata=None, seed=20261125):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if (x.ndim != 2 or x.shape[1] != len(names) or y.shape != (len(x), 3)
                or len(x) < 2 * min_leaf or min_leaf < 1 or not 0 <= max_depth <= 8 or trees < 1
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("invalid forest training data or configuration")
        rng = np.random.default_rng(seed)
        normalized = y / np.maximum(y.std(axis=0), .01)
        built = []
        for _ in range(trees):
            features, thresholds, left, right, values = [], [], [], [], []

            def build(indices, depth):
                node = len(features)
                features.append(-1)
                thresholds.append(0.)
                left.append(0)
                right.append(0)
                values.append(y[indices].mean(axis=0))
                if depth >= max_depth or len(indices) < 2 * min_leaf:
                    return node
                loss = float(normalized[indices].var(axis=0).sum() * len(indices))
                best = None
                for feature in rng.choice(x.shape[1], min(12, x.shape[1]), replace=False):
                    column = x[indices, feature]
                    low, high = column.min(), column.max()
                    if high - low < 1e-10:
                        continue
                    for threshold in rng.uniform(low, high, 3):
                        mask = column <= threshold
                        a, b = indices[mask], indices[~mask]
                        if min(len(a), len(b)) < min_leaf:
                            continue
                        proposed = float(normalized[a].var(axis=0).sum() * len(a)
                                         + normalized[b].var(axis=0).sum() * len(b))
                        if proposed < loss - 1e-10:
                            loss, best = proposed, (int(feature), float(threshold), a, b)
                if best is not None:
                    feature, threshold, a, b = best
                    features[node], thresholds[node] = feature, threshold
                    left[node], right[node] = build(a, depth + 1), build(b, depth + 1)
                return node

            build(rng.integers(len(x), size=len(x)), 0)
            built.append((features, thresholds, left, right, values))
        width = max(len(tree[0]) for tree in built)
        f = np.full((trees, width), -1, dtype=int)
        t, l, r = np.zeros((trees, width)), np.zeros((trees, width), dtype=int), np.zeros((trees, width), dtype=int)
        v = np.zeros((trees, width, 3))
        for i, (features, thresholds, left, right, values) in enumerate(built):
            n = len(features)
            f[i, :n], t[i, :n], l[i, :n], r[i, :n], v[i, :n] = features, thresholds, left, right, values
        meta = dict(metadata or {}, max_depth=max_depth, min_leaf=min_leaf, trees=trees,
                    target_min=y.min(axis=0).tolist(), target_max=y.max(axis=0).tolist())
        return cls(names, f, t, l, r, v, meta)

    def tree_predictions(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[1] != len(self.names) or not np.isfinite(x).all():
            raise ValueError("forest observation schema/nonfinite mismatch")
        result = np.empty((len(self.feature), len(x), 3))
        for tree in range(len(self.feature)):
            nodes = np.zeros(len(x), dtype=int)
            for _ in range(self.metadata["max_depth"] + 1):
                feature = self.feature[tree, nodes]
                active = np.flatnonzero(feature >= 0)
                if not len(active):
                    break
                current = nodes[active]
                use_left = x[active, feature[active]] <= self.threshold[tree, current]
                nodes[active] = np.where(use_left, self.left[tree, current], self.right[tree, current])
            if (self.feature[tree, nodes] >= 0).any():
                raise ValueError("forest contains overdeep or cyclic paths")
            result[tree] = self.values[tree, nodes]
        return result

    def predict(self, x):
        return self.tree_predictions(x).mean(axis=0)

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise ValueError("refusing to overwrite trained forest")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            np.savez_compressed(f, format=self.format, names=self.names, feature=self.feature, threshold=self.threshold,
                                left=self.left, right=self.right, values=self.values, metadata=json.dumps(self.metadata, sort_keys=True))

    @classmethod
    def load(cls, path, names, role="post_sizing"):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            if (str(data["format"]) != cls.format or tuple(data["names"].tolist()) != tuple(names)
                    or metadata.get("role") != role or metadata.get("training_split") != "training"):
                raise ValueError("incompatible forest format, observations, role or training split")
            return cls(names, *(data[k].copy() for k in ("feature", "threshold", "left", "right", "values")), metadata)


def predicted_components(raw_metrics, residuals):
    raw_metrics = np.asarray(raw_metrics, dtype=float)
    physical = np.broadcast_to(raw_metrics, residuals.shape).copy()
    physical[:, :, :2] *= np.exp(np.clip(residuals[:, :, :2], -4., 4.))
    physical[:, :, 2] = np.clip(physical[:, :, 2] + residuals[:, :, 2], 0, 1)
    return physical
