"""Recompute replay rewards using reference metrics from training shards."""

import json

import numpy as np
import torch

from project.ml.initial_placement.transformer_dataset import LayoutDataset
from project.ml.layout_refinement.geometry import ProblemInput
from project.scripts.experiment_store import sha256

from ..v013_calibrated_quality.objective import CalibratedObjective
from .cases import solve_inputs
from .search import FEATURE_NAMES, REWARD_SCALE


def log_cost(features, estimates, targets):
    """Official R=1 cost from observed geometry and training-only references."""
    indices = [FEATURE_NAMES.index(name) for name in ("wire_ratio", "area_ratio")]
    actual = np.expm1(features[:, indices].astype(np.float64)) * estimates
    gaps = np.maximum(0., (actual - targets) / np.maximum(1e-6, targets))
    indices = [FEATURE_NAMES.index(name) for name in ("boundary", "grouping", "mib")]
    violations = features[:, indices].sum(axis=1, dtype=np.float64)
    return np.minimum(np.log(9.999999), np.log1p(.5 * gaps.sum(axis=1)) + 2. * violations)


def relabel(replay_dir, root, reference_path, reference):
    report = json.loads((replay_dir / "summary.json").read_text(encoding="utf-8"))
    source = report["source"]
    data = LayoutDataset(root, "training", preload=False)
    expected = dict(split="training", split_audit_sha256=data.split_audit_sha256,
                    dataset_manifest_sha256=sha256(root / "manifest.json"),
                    reference_sha256=sha256(reference_path))
    if any(source.get(key) != value for key, value in expected.items()):
        raise ValueError("relabeling requires the same audited training data and reference estimator")
    model = torch.load(replay_dir / "model.pt", weights_only=True, map_location="cpu")
    replay = replay_dir / "transitions.npz"
    if (model["features"] != FEATURE_NAMES
            or model["training"]["replay_sha256"] != sha256(replay)):
        raise ValueError("replay schema or fingerprint mismatch")
    with np.load(replay, allow_pickle=False) as arrays:
        x, actions, gains, x_next, mask = (arrays[key] for key in
                                           ("features", "actions", "rewards", "next_features", "next_mask"))
    training_groups = {f"{data.records[shard]['sha256'][:16]}:{index}": (shard, index)
                       for shard, index in data.indices}
    reward = np.empty_like(gains)
    offset = 0
    for record in report["cases"]:
        shard_id, index = training_groups[record["group"]]
        shard = data.shards[shard_id]
        objective = CalibratedObjective(ProblemInput.from_solve(*solve_inputs(shard, index)), reference)
        estimates = np.array([objective.wire_reference, objective.area_reference])
        labels = shard[6][index].reshape(-1).numpy()
        targets = np.array([float(labels[-2] + labels[-1]), float(labels[0])])
        stop = offset + record["transitions"]
        subset = slice(offset, stop)
        reward[subset] = REWARD_SCALE * (log_cost(x[subset], estimates, targets)
                                         - log_cost(x_next[subset], estimates, targets))
        offset = stop
    if offset != len(x) or not np.isfinite(reward).all():
        raise ValueError("malformed replay records or invalid reward")
    return (x, actions, reward, x_next, mask), report
