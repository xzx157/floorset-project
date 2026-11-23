"""One isolated geometry evaluation from the raw state's reference dimensions."""

from dataclasses import dataclass, field
import math
import time

import numpy as np

from ..v003_topology_ppo.ecbl import Incompatible
from ..v002_fixed_rooms.checks import check_layout
from ..v013_calibrated_quality.geometry import optimize_geometry


@dataclass
class Evaluation:
    layout: np.ndarray | None = None
    cost: float = math.inf
    trials: int = 0
    calls: int = 0
    lp_calls: int = 0
    failures: int = 0
    failure_reasons: dict = field(default_factory=dict)
    last_error: str | None = None

    def reject(self, reason, detail=None):
        self.failures += 1
        self.failure_reasons[reason] = self.failure_reasons.get(reason, 0) + 1
        if detail:
            self.last_error = str(detail)


def _units(problem, state):
    free = ~problem.constraints[:, :2].any(axis=1)
    groups = {}
    for i in state.topology.order:
        if i < len(free) and free[i]:
            group = problem.constraints[i, 2]
            key = (group, problem.area_targets[i]) if group else (0, i)
            groups.setdefault(key, []).append(i)
    return list(groups.values())


def evaluate_sizes(env, state, config, call_limit, deadline, per_call_seconds, seed, observer=None):
    result = Evaluation()
    center = env.sizes.copy()
    problem = env.problem

    def available():
        return (result.trials < config.size_trials and result.calls < call_limit
                and time.perf_counter() < deadline)

    def try_sizes(sizes):
        nonlocal center
        result.trials += 1
        try:
            rooms, raw = state.decoder.fixed_rooms(sizes, state.raw[:, :2])
        except Incompatible:
            result.reject("incompatible_shape")
            return
        except ValueError as exc:
            result.reject("invalid_partition", exc)
            return
        seconds = min(per_call_seconds, deadline - time.perf_counter())
        if seconds <= 0:
            result.reject("deadline")
            return
        result.calls += 1
        solved = optimize_geometry(problem, rooms, raw, seconds, seed + result.calls - 1, objective=env.objective)
        result.lp_calls += solved.diagnostics["lp_calls"]
        if solved.status != "ok":
            result.reject(solved.status, solved.diagnostics.get("error"))
            if observer is not None: observer(result)
            return
        if not check_layout(problem, solved.layout, rooms).is_feasible:
            result.reject("hard_check")
            if observer is not None: observer(result)
            return
        cost = env.objective.measure(solved.layout)[0]
        if time.perf_counter() <= deadline and cost < result.cost:
            result.layout, result.cost, center = solved.layout.copy(), cost, sizes.copy()
        if observer is not None: observer(result)

    if available():
        try_sizes(center)
    for unit in _units(problem, state):
        if not available():
            break
        origin = center.copy()
        z = float(np.log(origin[unit, 0] / origin[unit, 1]).mean()) / 2
        side = np.sqrt(problem.area_targets[unit])
        for direction in (1, -1):
            if not available():
                break
            exponent = z + direction * config.z_step
            with np.errstate(over="ignore", under="ignore"):
                wh = np.column_stack((np.exp(np.log(side) + exponent),
                                      np.exp(np.log(side) - exponent)))
            if not np.isfinite(wh).all() or (wh <= 0).any():
                result.trials += 1
                result.reject("nonfinite_shape")
                continue
            sizes = origin.copy()
            sizes[unit] = wh
            try_sizes(sizes)
    return result
