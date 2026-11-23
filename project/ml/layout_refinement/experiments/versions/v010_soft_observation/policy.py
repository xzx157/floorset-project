"""A strict v2 observation schema around the existing CPU PPO implementation."""

import json
import os
from pathlib import Path
import tempfile

import numpy as np

from ..v003_topology_ppo.environment import (
    MOVE_FEATURES as LEGACY_MOVE_FEATURES, STATE_FEATURES as LEGACY_STATE_FEATURES,
)
from ..v003_topology_ppo.ppo import Policy as LegacyPolicy, PPOTrainer, Transition
from .environment import MOVE_FEATURES, OBSERVATION_SCHEMA, STATE_FEATURES


class Policy(LegacyPolicy):
    format = "ecbl_ppo/v2"

    def __init__(self, seed=0, hidden=24):
        if not isinstance(hidden, int) or hidden < 1:
            raise ValueError("hidden width must be a positive integer")
        rng = np.random.default_rng(seed)
        self.parameters = {}
        for name, inputs in (("actor", len(MOVE_FEATURES)), ("critic", len(STATE_FEATURES))):
            self.parameters[name + "_w"] = rng.normal(0, 1 / np.sqrt(inputs), (inputs, hidden))
            self.parameters[name + "_b"] = np.zeros(hidden)
            self.parameters[name + "_out"] = rng.normal(0, .1 / np.sqrt(hidden), hidden)
        self.parameters["critic_offset"] = np.zeros(1)
        self.metadata = {}

    @classmethod
    def from_legacy(cls, legacy):
        """Explicit zero-extension, preserving both legacy outputs before training."""
        if legacy.format != LegacyPolicy.format:
            raise ValueError("expected an ecbl_ppo/v1 policy for explicit migration")
        result = cls(hidden=len(legacy.parameters["actor_b"]))
        for name, features, previous in (
            ("actor", MOVE_FEATURES, LEGACY_MOVE_FEATURES),
            ("critic", STATE_FEATURES, LEGACY_STATE_FEATURES),
        ):
            weights = result.parameters[name + "_w"]
            weights[:] = 0.
            for old_index, feature in enumerate(previous):
                weights[features.index(feature)] = legacy.parameters[name + "_w"][old_index]
        for name in result.parameters:
            if name not in ("actor_w", "critic_w"):
                result.parameters[name][:] = legacy.parameters[name]
        result.metadata = dict(legacy.metadata)
        result.metadata["observation_migration"] = dict(
            source_format=legacy.format, target_format=cls.format,
            new_input_weights="zeros", mapping="feature_names",
        )
        return result

    def save(self, path, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        info = dict(format=self.format, observation_schema=OBSERVATION_SCHEMA,
                    state_features=STATE_FEATURES, move_features=MOVE_FEATURES,
                    metadata=self.metadata if metadata is None else metadata)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, info=json.dumps(info, allow_nan=False), **self.parameters)
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            info = json.loads(archive["info"].item())
            if (info.get("format") != cls.format
                    or info.get("observation_schema") != OBSERVATION_SCHEMA
                    or tuple(info.get("state_features", ())) != STATE_FEATURES
                    or tuple(info.get("move_features", ())) != MOVE_FEATURES):
                raise ValueError("expected ecbl_ppo/v2 soft observations; migrate v1 explicitly")
            result = cls(hidden=len(archive["actor_b"]))
            for name, target in result.parameters.items():
                value = archive[name]
                if value.shape != target.shape or not np.isfinite(value).all():
                    raise ValueError(f"invalid checkpoint parameter {name}")
                target[:] = value
        result.metadata = info["metadata"]
        return result


__all__ = ["Policy", "PPOTrainer", "Transition"]
