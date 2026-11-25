"""Extend the frozen ECBL menu with input-only soft-constraint statistics."""

import numpy as np

from ..v001_lp_geometry.checks import evaluate_soft_constraints
from ..v003_topology_ppo.environment import (
    MOVE_FEATURES as LEGACY_MOVE_FEATURES,
    STATE_FEATURES as LEGACY_STATE_FEATURES,
    TopologyEnvironment as LegacyEnvironment,
)


OBSERVATION_SCHEMA = "ecbl_raw_soft/v2"
SOFT_FEATURES = (
    "boundary_violations_relative", "grouping_violations_relative",
    "mib_violations_relative", "soft_violations_relative",
)
DELTA_SOFT_FEATURES = tuple("delta_" + name for name in SOFT_FEATURES)
STATE_FEATURES = LEGACY_STATE_FEATURES + SOFT_FEATURES
MOVE_FEATURES = (STATE_FEATURES + LEGACY_MOVE_FEATURES[9:14]
                 + DELTA_SOFT_FEATURES + LEGACY_MOVE_FEATURES[14:])
_LEGACY_COLUMNS = [MOVE_FEATURES.index(name) for name in LEGACY_MOVE_FEATURES]
_SOFT_COLUMNS = [MOVE_FEATURES.index(name) for name in SOFT_FEATURES]
_DELTA_COLUMNS = [MOVE_FEATURES.index(name) for name in DELTA_SOFT_FEATURES]


class TopologyEnvironment:
    """Preserve legacy editing and RNG exactly, and augment its observations."""

    def __init__(self, problem, initial, extend_factor, topology=None):
        self._legacy = LegacyEnvironment(problem, initial, extend_factor, topology)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_legacy"), name)

    def soft_features(self, layout):
        stats = evaluate_soft_constraints(self.problem, layout)
        denominator = max(1, stats.max_possible_violations)
        return np.array((stats.boundary_violations / denominator,
                         stats.grouping_violations / denominator,
                         stats.mib_violations / denominator,
                         stats.violations_relative), dtype=np.float64)

    def features(self, state, phase):
        return np.r_[self._legacy.features(state, phase), self.soft_features(state.raw)]

    def choices(self, state, step, horizon, limit, rng, deadline_reached):
        old_state, old_moves, options = self._legacy.choices(
            state, step, horizon, limit, rng, deadline_reached)
        current = self.soft_features(state.raw)
        observation = np.r_[old_state, current]
        moves = np.zeros((len(options), len(MOVE_FEATURES)), dtype=np.float64)
        moves[:, _LEGACY_COLUMNS] = old_moves
        if options:
            moves[:, _SOFT_COLUMNS] = current
            moves[:, _DELTA_COLUMNS] = np.array([
                self.soft_features(candidate.raw) - current for _, candidate in options
            ])
        return observation, moves, options
