"""One position LP inside immutable decoded rooms; no shape or frame variables."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from ..v001_lp_geometry.contracts import GeometryResult as BaseResult
from ..v001_lp_geometry.contracts import ProblemInput, array_copy
from ..v001_lp_geometry.geometry import _Expired, _LinearProgram
from ..v001_lp_geometry.objective import InputObjective
from .checks import check_layout
from .rooms import ROOM_TOLERANCE, as_fixed_rooms


@dataclass(frozen=True)
class GeometryConfig:
    gap_weight: float = 2.0
    movement_weight: float = 1e-7
    contact_fraction: float = 1e-3

    def __post_init__(self):
        for name in ("gap_weight", "movement_weight", "contact_fraction"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.contact_fraction >= 1:
            raise ValueError("contact_fraction must be less than one")


@dataclass
class GeometryResult(BaseResult):
    schema_version: int = 2


def _contact_forest(problem, decoded, reference):
    """Only rooms sharing a positive-length edge can support block contact."""
    assigned = decoded.rooms[decoded.block_to_room]
    forest = []
    for group in np.unique(problem.constraints[:, 3]):
        if group == 0:
            continue
        members = np.flatnonzero(problem.constraints[:, 3] == group).tolist()
        parent = {i: i for i in members}

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        candidates = []
        for offset, i in enumerate(members):
            for j in members[offset + 1:]:
                for axis in (0, 1):
                    tangent = 1 - axis
                    length = min(assigned[i, tangent] + assigned[i, tangent + 2],
                                 assigned[j, tangent] + assigned[j, tangent + 2])
                    length -= max(assigned[i, tangent], assigned[j, tangent])
                    if length <= 0:
                        continue
                    for a, b in ((i, j), (j, i)):
                        if abs(assigned[a, axis] + assigned[a, axis + 2] - assigned[b, axis]) > 1e-9:
                            continue
                        gap = abs(reference[b, axis] - reference[a, axis] - reference[a, axis + 2])
                        excess = max(0., reference[a, tangent] - reference[b, tangent] - reference[b, tangent + 2],
                                     reference[b, tangent] - reference[a, tangent] - reference[a, tangent + 2])
                        candidates.append((gap + excess, axis, a, b, length))
        for _, axis, a, b, length in sorted(candidates):
            if root(a) != root(b):
                parent[root(a)] = root(b)
                forest.append((axis, a, b, length))
    return forest


def _position_lp(problem, decoded, reference, objective, config, deadline, diagnostics):
    n = problem.block_count
    low, high = decoded.block_bounds()
    sizes = decoded.block_sizes
    slack = np.maximum(0., high - low)
    anchored = problem.constraints[:, 1] != 0
    lp = _LinearProgram()
    for axis in (0, 1):
        for i in range(n):
            offset = float(problem.target_positions[i, axis] - low[i, axis])
            offset = float(np.clip(offset, 0., slack[i, axis]))
            bounds = (offset, offset) if anchored[i] else (0., float(slack[i, axis]))
            lp.variable(bounds=bounds)
    for axis in (0, 1):
        for i in range(n):
            k = i + axis * n
            delta = lp.variable(config.movement_weight / objective.scale)
            old_offset = reference[i, axis] - low[i, axis]
            lp.row({k: 1, delta: -1}, old_offset)
            lp.row({k: -1, delta: -1}, -old_offset)
    centers = low + sizes / 2
    for first, second, weight in problem.b2b_connectivity:
        i, j = int(first), int(second)
        if i == j or weight == 0:
            continue
        for axis in (0, 1):
            delta = lp.variable(.5 * weight / objective.wire_reference)
            constant = centers[j, axis] - centers[i, axis]
            lp.row({i + axis * n: 1, j + axis * n: -1, delta: -1}, constant)
            lp.row({i + axis * n: -1, j + axis * n: 1, delta: -1}, -constant)
    for pin_id, block_id, weight in problem.p2b_connectivity:
        i, p = int(block_id), int(pin_id)
        if weight == 0:
            continue
        for axis in (0, 1):
            delta = lp.variable(.5 * weight / objective.wire_reference)
            constant = problem.pins_pos[p, axis] - centers[i, axis]
            lp.row({i + axis * n: 1, delta: -1}, constant)
            lp.row({i + axis * n: -1, delta: -1}, -constant)
    left, bottom, width, height = decoded.frame
    right, top = left + width, bottom + height
    gap_cost = config.gap_weight / objective.scale
    for i, code in enumerate(problem.constraints[:, 4]):
        if code == 0:
            continue
        gap = lp.variable(gap_cost)
        for bit, terms, bound in (
            (1, {i: 1, gap: -1}, left - low[i, 0]),
            (2, {i: -1, gap: -1}, low[i, 0] + sizes[i, 0] - right),
            (4, {i + n: -1, gap: -1}, low[i, 1] + sizes[i, 1] - top),
            (8, {i + n: 1, gap: -1}, bottom - low[i, 1]),
        ):
            if code & bit:
                lp.row(terms, bound)
    forest = _contact_forest(problem, decoded, reference)
    diagnostics["group_contact_edges"] = len(forest)
    for axis, a, b, length in forest:
        gap = lp.variable(gap_cost)
        lp.row({b + axis * n: 1, a + axis * n: -1, gap: -1},
               low[a, axis] + sizes[a, axis] - low[b, axis])
        tangent = 1 - axis
        margin = min(config.contact_fraction * min(sizes[a, tangent], sizes[b, tangent]), length / 2)
        for i, j in ((a, b), (b, a)):
            excess = lp.variable(gap_cost)
            lp.row({i + tangent * n: 1, j + tangent * n: -1, excess: -1},
                   low[j, tangent] + sizes[j, tangent] - low[i, tangent] - margin)
    diagnostics.update(position_variables=2 * n, room_variables=0, frame_variables=0,
                       size_variables=0, lp_variables=len(lp.cost),
                       lp_objective_terms=["wire", "boundary_gap", "group_gap", "movement"])
    return lp.solve(deadline, diagnostics)


def optimize_geometry(problem: ProblemInput, rooms, warm_start, max_seconds: float,
                      seed: int = 0, *, config: GeometryConfig | None = None) -> GeometryResult:
    """Optimize only block offsets inside the supplied fixed decoded rooms."""
    started = time.perf_counter()
    budget = None
    objective = None
    diagnostics = {"lp_calls": 0, "solver": "scipy/highs-ds", "threads": 2,
                   "rejected_candidates": 0}

    def finish(status, layout=None, cost=None, soft=None, reason=""):
        elapsed = time.perf_counter() - started
        diagnostics.update(reason=reason, budget_seconds=budget,
                           budget_overrun_seconds=None if budget is None else max(0., elapsed - budget))
        return GeometryResult(status=status, layout=None if layout is None else layout.copy(),
                              elapsed_seconds=elapsed, cost=cost,
                              objective_id=None if objective is None else objective.objective_id,
                              soft_violations=soft, diagnostics=diagnostics)

    try:
        if isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float, np.integer, np.floating)):
            raise ValueError("max_seconds must be finite and nonnegative")
        if not math.isfinite(max_seconds) or max_seconds < 0:
            raise ValueError("max_seconds must be finite and nonnegative")
        budget = float(max_seconds)
        if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        diagnostics["seed"] = int(seed)
        if budget == 0:
            return finish("timeout", reason="zero_budget")
        deadline = started + budget
        config = GeometryConfig() if config is None else config
        if not isinstance(problem, ProblemInput) or not isinstance(config, GeometryConfig):
            raise ValueError("Expected ProblemInput and fixed-room GeometryConfig")
        decoded = as_fixed_rooms(rooms)
        if len(decoded.block_sizes) != problem.block_count:
            raise ValueError("Fixed room mapping must contain exactly N blocks")
        diagnostics.update(rooms_sha256=decoded.fingerprint, fixed_frame=decoded.frame.tolist(),
                           fixed_frame_area=float(decoded.frame[2:].prod()), encoding=decoded.encoding)
        warm = array_copy(warm_start)
        if not check_layout(problem, warm).is_feasible:
            raise ValueError("warm_start must be hard-legal for the original problem")
        low, high = decoded.block_bounds()
        if (high < low - ROOM_TOLERANCE).any():
            return finish("infeasible", reason="block_does_not_fit_room")
        rigid = (problem.constraints[:, :2] != 0).any(axis=1)
        anchored = problem.constraints[:, 1] != 0
        if not np.array_equal(decoded.block_sizes[rigid], problem.target_positions[rigid, 2:]):
            return finish("infeasible", reason="fixed_size_mismatch")
        given = problem.target_positions[anchored, :2]
        if ((given < low[anchored] - ROOM_TOLERANCE)
                | (given > high[anchored] + ROOM_TOLERANCE)).any():
            return finish("infeasible", reason="preplaced_outside_assigned_room")
        reference = np.c_[np.maximum(low, np.minimum(np.maximum(low, high), warm[:, :2])), decoded.block_sizes]
        # Check target areas independently of the old warm-start dimensions.
        free = ~rigid
        if (abs(decoded.block_sizes[free].prod(axis=1) / problem.area_targets[free] - 1) > .01).any():
            return finish("infeasible", reason="given_sizes_violate_area")
        objective = InputObjective(problem)
        best, best_cost, best_soft = None, math.inf, None

        def consider(candidate):
            nonlocal best, best_cost, best_soft
            checked = check_layout(problem, candidate, decoded)
            if not checked.is_feasible:
                diagnostics["rejected_candidates"] += 1
                diagnostics["last_rejection"] = checked.reason
                return
            cost, soft, metrics = objective.measure(candidate)
            if not math.isfinite(cost):
                raise ValueError("Nonfinite objective")
            if cost < best_cost - 1e-12:
                best, best_cost, best_soft = candidate.copy(), cost, soft
                diagnostics["final_metrics"] = metrics

        if check_layout(problem, warm, decoded).is_feasible:
            consider(warm)
        if time.perf_counter() >= deadline:
            raise _Expired
        if problem.block_count == 0:
            if best is None:
                consider(np.empty((0, 4)))
            return finish("ok", best, best_cost, best_soft, "empty_instance")
        result = _position_lp(problem, decoded, reference, objective, config, deadline, diagnostics)
        diagnostics["last_solver_status"] = int(result.status)
        if result.status == 1 or time.perf_counter() >= deadline:
            raise _Expired
        if result.status == 2:
            return finish("infeasible", reason="fixed_room_lp_infeasible")
        if not result.success or result.x is None or not np.isfinite(result.x).all():
            raise RuntimeError(f"LP failed: {result.message}")
        offsets = result.x[:2 * problem.block_count].reshape(2, -1).T
        offsets = np.clip(offsets, 0., np.maximum(0., high - low))
        candidate = np.c_[low + offsets, decoded.block_sizes]
        candidate[anchored] = problem.target_positions[anchored]
        consider(candidate)
        if time.perf_counter() >= deadline:
            raise _Expired
        if best is None:
            return finish("infeasible", reason="no_checked_room_candidate")
        return finish("ok", best, best_cost, best_soft, "best_checked_room_candidate")
    except _Expired:
        return finish("timeout", reason="time_limit")
    except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
        diagnostics["error"] = str(exc)
        return finish("error", reason=type(exc).__name__)
