"""v002 fixed-room geometry with an explicit, problem-frozen cost objective."""

import math
import time
import numpy as np
from ..v001_lp_geometry.contracts import ProblemInput, array_copy
from ..v001_lp_geometry.geometry import _Expired
from ..v002_fixed_rooms.geometry import GeometryConfig, GeometryResult, _position_lp
from ..v002_fixed_rooms.checks import check_layout
from ..v002_fixed_rooms.rooms import ROOM_TOLERANCE, as_fixed_rooms


def optimize_geometry(problem: ProblemInput, rooms, warm_start, max_seconds: float,
                      seed: int = 0, *, objective, config: GeometryConfig | None = None) -> GeometryResult:
    """Optimize only block offsets inside the supplied fixed decoded rooms."""
    started = time.perf_counter()
    budget = None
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
        if objective.problem is not problem:
            raise ValueError("objective belongs to another problem")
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
