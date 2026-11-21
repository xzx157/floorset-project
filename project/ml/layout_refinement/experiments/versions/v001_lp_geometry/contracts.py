"""Input-only types for the v1 geometry handoff; no torch dependency."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np


def array_copy(value, dtype=np.float64):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.array(value, dtype=dtype, copy=True)


def matrix(value, columns, name):
    result = array_copy(value)
    if result.size == 0:
        result = result.reshape(0, columns)
    if result.ndim != 2 or result.shape[1] != columns or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite [M,{columns}] array")
    return result


@dataclass(frozen=True)
class ProblemInput:
    block_count: int
    area_targets: np.ndarray
    b2b_connectivity: np.ndarray
    p2b_connectivity: np.ndarray
    pins_pos: np.ndarray
    constraints: np.ndarray
    target_positions: np.ndarray | None = None

    def __post_init__(self):
        n = self.block_count
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError("block_count must be a nonnegative integer")
        areas = array_copy(self.area_targets)
        if areas.shape != (n,) or not np.isfinite(areas).all() or (areas <= 0).any():
            raise ValueError("area_targets must have N positive finite entries")
        if not np.isfinite(areas.sum()):
            raise ValueError("Total target area must be finite")
        flags = matrix(self.constraints, 5, "constraints")
        if flags.shape != (n, 5) or (flags != np.floor(flags)).any() or (flags < 0).any():
            raise ValueError("constraints must be nonnegative integers [N,5]")
        if not np.isin(flags[:, :2], [0, 1]).all() or (flags[:, 4] > 15).any():
            raise ValueError("Invalid fixed/preplaced flags or boundary mask")
        flags = flags.astype(np.int64)
        pins = matrix(self.pins_pos, 2, "pins_pos")
        b2b = matrix(self.b2b_connectivity, 3, "b2b_connectivity")
        p2b = matrix(self.p2b_connectivity, 3, "p2b_connectivity")
        for edges, limits in ((b2b, (n, n)), (p2b, (len(pins), n))):
            if (edges[:, 2] < 0).any():
                raise ValueError("Connection weights must be nonnegative")
            for axis, limit in enumerate(limits):
                ids = edges[:, axis]
                if ((ids != np.floor(ids)) | (ids < 0) | (ids >= limit)).any():
                    raise ValueError("Connection endpoints must be valid integer IDs")
        if not np.isfinite(b2b[:, 2].sum() + p2b[:, 2].sum()):
            raise ValueError("Total connection weight must be finite")
        rigid = (flags[:, :2] != 0).any(axis=1)
        anchored = flags[:, 1] != 0
        known = np.full((n, 4), -1.0)
        if self.target_positions is None:
            if rigid.any():
                raise ValueError("Known fixed/preplaced geometry is required")
        else:
            supplied = matrix(self.target_positions, 4, "target_positions")
            if supplied.shape != (n, 4):
                raise ValueError("target_positions must have shape [N,4]")
            known[rigid, 2:] = supplied[rigid, 2:]
            known[anchored] = supplied[anchored]
        if (known[rigid, 2:] <= 0).any() or (known[anchored, :2] < 0).any():
            raise ValueError("Invalid fixed/preplaced geometry")
        for name, value in (("area_targets", areas), ("constraints", flags),
                            ("pins_pos", pins), ("b2b_connectivity", b2b),
                            ("p2b_connectivity", p2b), ("target_positions", known)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "block_count", int(n))

    @classmethod
    def from_solve(cls, block_count, area_targets, b2b_connectivity,
                   p2b_connectivity, pins_pos, constraints, target_positions=None):
        """Trim official trailing block padding and wholly padded edge rows."""
        areas = array_copy(area_targets)
        if areas.ndim != 1 or len(areas) < block_count or (areas[block_count:] != -1).any():
            raise ValueError("Invalid block padding")
        flags = matrix(constraints, 5, "constraints")
        if len(flags) < block_count:
            raise ValueError("Missing block constraints")

        def edges_without_padding(value):
            edges = matrix(value, 3, "connectivity")
            padding = (edges[:, :2] == -1).all(axis=1) & np.isin(edges[:, 2], [-1, 0])
            return edges[~padding]

        known = None if target_positions is None else matrix(target_positions, 4, "target_positions")
        if known is not None:
            if len(known) < block_count:
                raise ValueError("Missing known block geometry")
            known = known[:block_count]
        return cls(block_count, areas[:block_count], edges_without_padding(b2b_connectivity),
                   edges_without_padding(p2b_connectivity), pins_pos,
                   flags[:block_count], known)


@dataclass(frozen=True)
class GeometryConfig:
    max_shape_trials: int = 8
    z_step: float = math.log(1.25)
    max_abs_z: float = math.log(4.0) / 2
    gap_weight: float = 2.0
    movement_weight: float = 1e-7
    contact_fraction: float = 1e-3

    def __post_init__(self):
        if isinstance(self.max_shape_trials, bool) or not isinstance(self.max_shape_trials, int) or self.max_shape_trials < 0:
            raise ValueError("max_shape_trials must be a nonnegative integer")
        for name in ("z_step", "max_abs_z", "gap_weight", "movement_weight", "contact_fraction"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.contact_fraction >= 1:
            raise ValueError("contact_fraction must be less than one")


@dataclass
class GeometryResult:
    status: str
    layout: np.ndarray | None
    elapsed_seconds: float
    cost: float | None = None
    objective_id: str | None = None
    soft_violations: Any = None
    diagnostics: dict = field(default_factory=dict)
