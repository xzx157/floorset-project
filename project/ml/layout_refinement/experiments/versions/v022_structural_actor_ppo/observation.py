"""Structural Actor observations and marginal graph-ranking target."""

import json
import os
from pathlib import Path
import tempfile

import numpy as np

from project.ml.layout_refinement.experiments.versions.v010_soft_observation.environment import (
    MOVE_FEATURES as V2_MOVE_FEATURES,
    STATE_FEATURES,
)
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import (
    Policy as V2Policy,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.environment import (
    CalibratedEnvironment,
)


OBSERVATION_SCHEMA = "ecbl_raw_soft_menu/v3"
MENU_FEATURES = (
    "guided_swap",
    "depth_fraction",
    "menu_raw_rank_fraction",
    "menu_raw_gap_to_best",
    "menu_raw_log_ratio_parent",
    "candidate_boundary_relative",
    "candidate_grouping_relative",
    "candidate_mib_relative",
    "candidate_soft_relative",
)
MOVE_FEATURES = tuple(V2_MOVE_FEATURES) + MENU_FEATURES


def marginal_reward(raw_best, actor_best):
    """Positive only when the Actor beats the no-Actor raw frontier."""
    raw_best, actor_best = float(raw_best), float(actor_best)
    if not np.isfinite(raw_best) or not np.isfinite(actor_best) or raw_best <= 0 or actor_best <= 0:
        raise ValueError("raw and actor costs must be finite and positive")
    return float(100. * np.log(raw_best / actor_best))


class Policy(V2Policy):
    """Zero-extended v2 actor with menu-structure inputs."""

    format = "ecbl_ppo/v3"

    def __init__(self, seed=0, hidden=24):
        if not isinstance(hidden, int) or hidden < 1:
            raise ValueError("hidden width must be positive")
        rng = np.random.default_rng(seed)
        self.parameters = {}
        for name, inputs in (("actor", len(MOVE_FEATURES)), ("critic", len(STATE_FEATURES))):
            self.parameters[name + "_w"] = rng.normal(0, 1 / np.sqrt(inputs), (inputs, hidden))
            self.parameters[name + "_b"] = np.zeros(hidden)
            self.parameters[name + "_out"] = rng.normal(0, .1 / np.sqrt(hidden), hidden)
        self.parameters["critic_offset"] = np.zeros(1)
        self.metadata = {}

    @classmethod
    def from_v2(cls, policy):
        if not isinstance(policy, V2Policy) or policy.format != V2Policy.format:
            raise ValueError("expected an ecbl_ppo/v2 policy")
        result = cls(hidden=len(policy.parameters["actor_b"]))
        result.parameters["actor_w"][:] = 0.
        mapping = {name: index for index, name in enumerate(MOVE_FEATURES)}
        for old_index, name in enumerate(V2_MOVE_FEATURES):
            result.parameters["actor_w"][mapping[name]] = policy.parameters["actor_w"][old_index]
        for name in ("actor_b", "actor_out", "critic_w", "critic_b", "critic_out", "critic_offset"):
            result.parameters[name][:] = policy.parameters[name]
        result.metadata = dict(policy.metadata)
        result.metadata["observation_migration"] = dict(
            source_format=V2Policy.format,
            target_format=cls.format,
            new_input_weights="zeros",
            added_features=list(MENU_FEATURES),
        )
        return result

    def save(self, path, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        info = dict(
            format=self.format,
            observation_schema=OBSERVATION_SCHEMA,
            state_features=STATE_FEATURES,
            move_features=MOVE_FEATURES,
            menu_features=MENU_FEATURES,
            metadata=self.metadata if metadata is None else metadata,
        )
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    info=json.dumps(info, allow_nan=False),
                    **self.parameters,
                )
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            info = json.loads(archive["info"].item())
            if (
                info.get("format") != cls.format
                or info.get("observation_schema") != OBSERVATION_SCHEMA
                or tuple(info.get("state_features", ())) != STATE_FEATURES
                or tuple(info.get("move_features", ())) != MOVE_FEATURES
            ):
                raise ValueError("expected ecbl_ppo/v3 structural observations")
            result = cls(hidden=len(archive["actor_b"]))
            for name, target in result.parameters.items():
                value = archive[name]
                if value.shape != target.shape or not np.isfinite(value).all():
                    raise ValueError(f"invalid checkpoint parameter {name}")
                target[:] = value
        result.metadata = info["metadata"]
        return result


class StructuralEnvironment(CalibratedEnvironment):
    """Add menu-relative raw and structural candidate context for the Actor."""

    def __init__(self, *args, max_depth=128, **kwargs):
        super().__init__(*args, **kwargs)
        if max_depth < 1:
            raise ValueError("max_depth must be positive")
        self.max_depth = int(max_depth)

    def move_features(self, parent, candidates, actions, period):
        base = super().move_features(parent, candidates, actions, period)
        if not candidates:
            return np.empty((0, len(MOVE_FEATURES)), dtype=np.float64)
        costs = np.asarray([float(node.raw_cost) for node in candidates])
        ranks = np.empty(len(costs), dtype=np.int64)
        ranks[np.argsort(costs, kind="stable")] = np.arange(len(costs))
        minimum = float(costs.min())
        scale = max(abs(float(parent.raw_cost)), 1e-8)
        denominator = max(1, len(costs) - 1)
        rank_fraction = ranks / denominator
        gap = np.clip((costs - minimum) / scale, 0., 10.)
        log_ratio = np.clip(
            np.log((costs + 1e-10) / (float(parent.raw_cost) + 1e-10)),
            -10.,
            10.,
        )
        structured = []
        for index, node in enumerate(candidates):
            soft = np.asarray(node.snapshot.features[9:13], dtype=np.float64)
            structured.append(
                np.r_[
                    float(getattr(node, "origin", "") == "guided_swap"),
                    node.depth / max(1, self.max_depth),
                    rank_fraction[index],
                    gap[index],
                    log_ratio[index],
                    soft,
                ]
            )
        return np.c_[base, np.asarray(structured, dtype=np.float64)]
