"""A compact recovery scorer with explicit full-cache raw position."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from project.ml.layout_refinement.experiments.versions.v023_rank_supervised_actor_ppo.ranking import (
    actor_scores,
)


ORIGINS = ("grow", "guided_swap", "shrink", "swap", "swap_fb", "turn")


def _augment(
    features,
    raw_costs,
    raw_ranks,
    cache_sizes,
    depths,
    origins,
    actor_values,
):
    features = np.asarray(features, dtype=np.float64)
    raw_costs = np.asarray(raw_costs, dtype=np.float64)
    raw_ranks = np.asarray(raw_ranks, dtype=np.float64)
    cache_sizes = np.maximum(np.asarray(cache_sizes, dtype=np.float64), 2.)
    depths = np.asarray(depths, dtype=np.float64)
    actor_values = np.asarray(actor_values, dtype=np.float64)
    rank_fraction = raw_ranks / np.maximum(1., cache_sizes - 1.)
    raw_gap = (raw_costs - raw_costs.min()) / max(float(abs(raw_costs.min())), 1e-8)
    actor_order = np.argsort(np.argsort(-actor_values, kind="stable"), kind="stable")
    actor_rank_fraction = actor_order / max(1., len(actor_order) - 1)
    guided = features[:, 36]
    swap = features[:, 22]
    swap_fb = features[:, 23]
    grow = features[:, 25]
    shrink = features[:, 26]
    depth = features[:, 37]
    soft = features[:, 41:45]
    origin_onehot = np.stack(
        [np.asarray([origin == name for origin in origins], dtype=float) for name in ORIGINS],
        axis=1,
    )
    extra = np.c_[
        rank_fraction,
        np.sqrt(rank_fraction),
        rank_fraction * rank_fraction,
        np.clip(raw_gap, 0., 1.),
        actor_values,
        actor_rank_fraction,
        origin_onehot,
        guided * rank_fraction,
        swap * rank_fraction,
        swap_fb * rank_fraction,
        grow * rank_fraction,
        shrink * rank_fraction,
        depth * rank_fraction,
        soft * rank_fraction[:, None],
    ]
    return np.c_[features, extra]


def group_features(group, policy):
    return _augment(
        group["features"],
        group["raw_costs"],
        group["raw_ranks"],
        group["cache_sizes"],
        group["depths"],
        group["origins"],
        actor_scores(policy, group["features"]),
    )


def node_features(nodes, policy, raw_ranks, cache_size):
    features = np.stack([node.actor_features for node in nodes])
    return _augment(
        features,
        [node.raw_cost for node in nodes],
        raw_ranks,
        [cache_size] * len(nodes),
        [node.depth for node in nodes],
        [node.origin for node in nodes],
        actor_scores(policy, features),
    )


class TailValue:
    format = "layout_tail_recovery/v1"

    def __init__(self, mean, scale, weights, metadata):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.metadata = dict(metadata)
        if (
            self.mean.ndim != 1
            or self.scale.shape != self.mean.shape
            or self.weights.shape != self.mean.shape
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.scale).all()
            or not np.isfinite(self.weights).all()
            or (self.scale <= 0).any()
        ):
            raise ValueError("invalid tail recovery model")

    @classmethod
    def fit(
        cls,
        groups,
        policy,
        *,
        l2=0.05,
        hard_weight=2.,
        tail_weight=3.,
        tail_start=6,
        metadata=None,
    ):
        if not groups or l2 < 0 or hard_weight < 0 or tail_weight < 0 or tail_start < 0:
            raise ValueError("invalid recovery training configuration")
        matrices = [group_features(group, policy) for group in groups]
        combined = np.concatenate(matrices)
        mean = combined.mean(axis=0)
        scale = combined.std(axis=0)
        scale[scale < 1e-8] = 1.
        standardized = [(matrix - mean) / scale for matrix in matrices]
        differences, labels, weights = [], [], []
        for matrix, group in zip(standardized, groups):
            costs = group["costs"]
            raw_costs = group["raw_costs"]
            raw_ranks = group["raw_ranks"]
            for i in range(len(costs)):
                for j in range(i + 1, len(costs)):
                    if abs(costs[i] - costs[j]) <= 1e-12:
                        continue
                    label = 1. if costs[i] < costs[j] else -1.
                    hard = label != (1. if raw_costs[i] < raw_costs[j] else -1.)
                    winner = i if label > 0 else j
                    weight = 1. + (hard_weight if hard else 0.)
                    if hard and raw_ranks[winner] >= tail_start:
                        weight += tail_weight
                    differences.append(matrix[i] - matrix[j])
                    labels.append(label)
                    weights.append(weight)
        differences = np.asarray(differences)
        labels = np.asarray(labels)
        weights = np.asarray(weights)

        def objective(weights_vector):
            scores = labels * (differences @ weights_vector)
            losses = np.logaddexp(0., -scores)
            loss = float(np.sum(weights * losses) / weights.sum() + .5 * l2 * weights_vector @ weights_vector)
            probability = np.exp(-np.logaddexp(0., scores))
            gradient = -(
                (differences * (weights * labels * probability)[:, None]).sum(axis=0)
                / weights.sum()
            ) + l2 * weights_vector
            return loss, gradient

        result = minimize(
            objective,
            np.zeros(differences.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=500),
        )
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f"tail recovery fit failed: {result.message}")
        meta = dict(
            metadata or {},
            role="tail_recovery",
            training_groups=len(groups),
            pair_count=int(len(labels)),
            l2=float(l2),
            hard_weight=float(hard_weight),
            tail_weight=float(tail_weight),
            tail_start=int(tail_start),
            loss=float(result.fun),
        )
        return cls(mean, scale, result.x, meta)

    def score(self, features):
        features = np.atleast_2d(np.asarray(features, dtype=np.float64))
        if features.shape[1] != len(self.weights):
            raise ValueError("tail recovery feature schema mismatch")
        return ((features - self.mean) / self.scale) @ self.weights

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise ValueError("refusing to overwrite tail recovery model")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez_compressed(
                stream,
                format=self.format,
                mean=self.mean,
                scale=self.scale,
                weights=self.weights,
                metadata=json.dumps(self.metadata, sort_keys=True),
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data["format"]) != cls.format:
                raise ValueError("expected a v029 tail recovery model")
            metadata = json.loads(str(data["metadata"]))
            return cls(data["mean"], data["scale"], data["weights"], metadata)


class TailClassifier:
    """Predict whether a full-cache tail candidate beats the raw-best label."""

    format = "layout_tail_recovery/v2"

    def __init__(self, mean, scale, weights, threshold, metadata):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.threshold = float(threshold)
        self.metadata = dict(metadata)
        if (
            self.mean.ndim != 1
            or self.scale.shape != self.mean.shape
            or self.weights.shape != self.mean.shape
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.scale).all()
            or not np.isfinite(self.weights).all()
            or (self.scale <= 0).any()
            or not 0 <= self.threshold <= 1
        ):
            raise ValueError("invalid tail recovery classifier")

    @classmethod
    def fit(
        cls,
        groups,
        policy,
        *,
        l2=0.05,
        positive_weight=None,
        metadata=None,
    ):
        if not groups or l2 < 0:
            raise ValueError("invalid recovery classifier configuration")
        features = [group_features(group, policy) for group in groups]
        combined = np.concatenate(features)
        mean = combined.mean(axis=0)
        scale = combined.std(axis=0)
        scale[scale < 1e-8] = 1.
        matrices = [(matrix - mean) / scale for matrix in features]
        x, y = [], []
        for matrix, group in zip(matrices, groups):
            raw_best = float(group["costs"][int(np.argmin(group["raw_costs"]))])
            x.append(matrix)
            y.append((group["costs"] < raw_best - 1e-9).astype(np.float64))
        x, y = np.concatenate(x), np.concatenate(y)
        positives = int(y.sum())
        if not 0 < positives < len(y):
            raise ValueError("tail classifier requires both recovery and baseline labels")
        if positive_weight is None:
            positive_weight = (len(y) - positives) / positives
        positive_weight = float(positive_weight)
        instance_weight = np.where(y > 0, positive_weight, 1.)

        def objective(weights_vector):
            logits = x @ weights_vector
            losses = np.logaddexp(0., logits) - y * logits
            loss = float(
                np.sum(instance_weight * losses) / instance_weight.sum()
                + .5 * l2 * weights_vector @ weights_vector
            )
            probability = 1. / (1. + np.exp(-np.clip(logits, -60., 60.)))
            gradient = (
                (x.T @ (instance_weight * (probability - y))) / instance_weight.sum()
                + l2 * weights_vector
            )
            return loss, gradient

        result = minimize(
            objective,
            np.zeros(x.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=500),
        )
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f"tail classifier fit failed: {result.message}")
        meta = dict(
            metadata or {},
            role="tail_recovery",
            model_kind="classifier",
            training_groups=len(groups),
            positives=positives,
            samples=len(y),
            l2=float(l2),
            positive_weight=positive_weight,
            loss=float(result.fun),
        )
        return cls(mean, scale, result.x, 0., meta)

    def predict_proba(self, features):
        features = np.atleast_2d(np.asarray(features, dtype=np.float64))
        if features.shape[1] != len(self.weights):
            raise ValueError("tail classifier feature schema mismatch")
        logits = ((features - self.mean) / self.scale) @ self.weights
        return 1. / (1. + np.exp(-np.clip(logits, -60., 60.)))

    def calibrate(self, groups, policy, *, tail_start=6):
        decisions = []
        for group in groups:
            scores = self.predict_proba(group_features(group, policy))
            eligible = np.flatnonzero(group["raw_ranks"] >= tail_start)
            if not len(eligible):
                continue
            raw_index = int(np.argmin(group["raw_costs"]))
            selected = int(eligible[np.argmax(scores[eligible])])
            decisions.append(
                (
                    float(scores[selected]),
                    float(group["costs"][selected] - group["costs"].min()),
                    float(group["costs"][raw_index] - group["costs"].min()),
                )
            )
        if not decisions:
            raise ValueError("tail classifier calibration has no eligible candidates")
        trials = []
        for threshold in np.linspace(0., .95, 96):
            regrets = [
                tail_regret if probability >= threshold else raw_regret
                for probability, tail_regret, raw_regret in decisions
            ]
            trials.append(
                dict(
                    threshold=float(threshold),
                    mean_regret=float(np.mean(regrets)),
                    activations=int(sum(
                        probability >= threshold for probability, _, _ in decisions
                    )),
                )
            )
        best = min(trials, key=lambda item: (item["mean_regret"], -item["threshold"]))
        self.threshold = float(best["threshold"])
        self.metadata["calibration"] = dict(
            groups=len(decisions),
            selected=best,
            trials=trials,
        )
        return best

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise ValueError("refusing to overwrite tail classifier model")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez_compressed(
                stream,
                format=self.format,
                mean=self.mean,
                scale=self.scale,
                weights=self.weights,
                threshold=self.threshold,
                metadata=json.dumps(self.metadata, sort_keys=True),
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data["format"]) != cls.format:
                raise ValueError("expected a v029 gated tail classifier")
            metadata = json.loads(str(data["metadata"]))
            return cls(
                data["mean"],
                data["scale"],
                data["weights"],
                float(data["threshold"]),
                metadata,
            )
