"""Anneal area-preserving shapes, then solve fixed-room LPs for the finalists."""

from dataclasses import dataclass
import heapq
import math
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..v002_fixed_rooms.checks import check_layout
from ..v013_calibrated_quality.geometry import optimize_geometry
from ..v003_topology_ppo.ecbl import Incompatible
from .greedy import Evaluation, _units, evaluate_sizes as greedy_sizes


@dataclass(frozen=True)
class AnnealingConfig:
    proposals: int = 512
    lp_trials: int = 16
    initial_temperature: float = .08
    final_temperature: float = .002
    greedy_fraction: float = .30
    screen_fraction: float = .60

    def __post_init__(self):
        for count in (self.proposals, self.lp_trials):
            if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
                raise ValueError("annealing proposal and LP counts must be positive integers")
        if not 0 < self.final_temperature <= self.initial_temperature < math.inf:
            raise ValueError("temperatures must be positive, finite, and nonincreasing")
        if not all(0 < fraction < 1 for fraction in (self.greedy_fraction, self.screen_fraction)):
            raise ValueError("sizing time fractions must be strictly between zero and one")


@dataclass
class AnnealedEvaluation(Evaluation):
    units: int = 0
    visited_units: int = 0
    scored_proposals: int = 0
    accepted_moves: int = 0
    uphill_moves: int = 0


class ScreeningObjective:
    """Evaluate the input objective with a shared vectorized contact graph."""

    def __init__(self, objective):
        self.objective = objective
        flags = objective.problem.constraints
        self.boundary = (flags[:, 4, None] & np.array([1, 2, 4, 8])) != 0
        self.mibs = [np.flatnonzero(flags[:, 2] == group)
                     for group in np.unique(flags[:, 2]) if group > 0]
        groups = flags[:, 3]
        active = groups[groups > 0]
        self.group_maximum = len(active) - len(np.unique(active))
        pairs = (groups[:, None] == groups) & (groups[:, None] > 0)
        self.left, self.right = np.nonzero(np.triu(pairs, k=1))
        self.maximum = max(1, self.group_maximum + sum(len(m) - 1 for m in self.mibs)
                           + int(self.boundary.any(axis=1).sum()))

    def measure(self, layout):
        xy = layout[:, :2]
        far = xy + layout[:, 2:]
        lo, hi = xy.min(axis=0), far.max(axis=0)
        distances = np.column_stack((xy[:, 0] - lo[0], far[:, 0] - hi[0],
                                     far[:, 1] - hi[1], xy[:, 1] - lo[1]))
        boundary = int((self.boundary & (np.abs(distances) >= 1e-6)).any(axis=1).sum())
        overlap = np.minimum(far[self.left], far[self.right]) - np.maximum(xy[self.left], xy[self.right])
        touching = (overlap >= 0).all(axis=1) & (overlap > 0).any(axis=1)
        grouping = self.group_maximum
        if touching.any():
            rows, cols = self.left[touching], self.right[touching]
            contacts = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(layout), len(layout)))
            grouping -= len(layout) - connected_components(contacts, directed=False, return_labels=False)
        mib = sum(len({(round(float(w), 4), round(float(h), 4)) for w, h in layout[members, 2:]}) - 1
                  for members in self.mibs)
        relative = (boundary + grouping + mib) / self.maximum
        wire = self.objective.wire(layout)
        area = float(np.prod(hi - lo))
        return float(self.objective.from_metrics(wire, area, relative))


def evaluate_sizes(env, state, search_config, config, call_limit, deadline, per_call_seconds, seed, observer=None):
    """Return the best fully checked placement for one fixed topology."""
    problem = env.problem
    units = _units(problem, state)
    call_limit = min(call_limit, config.lp_trials)
    now = time.perf_counter()
    if min(call_limit, per_call_seconds) <= 0 or now >= deadline:
        return AnnealedEvaluation(units=len(units))
    can_anneal = bool(units) and call_limit > search_config.size_trials
    greedy_deadline = now + config.greedy_fraction * (deadline - now) if can_anneal else deadline
    baseline = greedy_sizes(env, state, search_config, call_limit, greedy_deadline, per_call_seconds, seed, observer=observer)
    result = AnnealedEvaluation(**vars(baseline), units=len(units))

    def refine(sizes):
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
        if time.perf_counter() <= deadline and solved.cost < result.cost:
            result.layout, result.cost = solved.layout.copy(), solved.cost
        if observer is not None: observer(result)

    def energy(sizes):
        try:
            _, raw = state.decoder.decode(sizes, state.raw[:, :2])
            cost = screening.measure(raw)
        except Incompatible:
            result.reject("incompatible_shape")
            return math.inf
        except ValueError as exc:
            result.reject("invalid_screen_layout", exc)
            return math.inf
        if not math.isfinite(cost) or cost <= 0:
            result.reject("nonfinite_energy")
            return math.inf
        return math.log(cost)

    current = env.sizes.copy() if baseline.layout is None else baseline.layout[:, 2:].copy()
    pool_limit = call_limit - result.calls
    now = time.perf_counter()
    if not units or pool_limit <= 0 or now >= deadline:
        return result
    screen_deadline = now + config.screen_fraction * (deadline - now)
    screening = ScreeningObjective(env.objective)
    current_energy = energy(current)
    scores = {current.tobytes(): current_energy}
    rng = np.random.default_rng(seed)
    log_side = .5 * np.log(problem.area_targets)
    log_initial = math.log(config.initial_temperature)
    log_cooling = math.log(config.final_temperature) - log_initial
    finalists = []
    visited = set()
    for step in range(config.proposals):
        if time.perf_counter() >= screen_deadline:
            break
        offset = step % len(units)
        if offset == 0:
            order = rng.permutation(len(units))
        index = int(order[offset])
        unit = units[index]
        visited.add(index)
        result.trials += 1
        progress = step / max(1, config.proposals - 1)
        temperature = math.exp(log_initial + log_cooling * progress)
        delta_z = search_config.z_step * (1 - .75 * progress) * (-1 if rng.integers(2) else 1)
        z = float((np.log(current[unit, 0]) - np.log(current[unit, 1])).mean()) / 2 + delta_z
        with np.errstate(over="ignore", under="ignore"):
            wh = np.exp(log_side[unit, None] + np.array([z, -z]))
        if not np.isfinite(wh).all() or (wh <= 0).any():
            result.reject("nonfinite_shape")
            continue
        proposal = current.copy()
        proposal[unit] = wh
        key = proposal.tobytes()
        if key not in scores:
            value = scores[key] = energy(proposal)
            if math.isfinite(value):
                result.scored_proposals += 1
                item = (-value, step, proposal)
                if len(finalists) < pool_limit:
                    heapq.heappush(finalists, item)
                elif value < -finalists[0][0]:
                    heapq.heapreplace(finalists, item)
        value = scores[key]
        if not math.isfinite(value):
            continue
        increase = value - current_energy
        if increase <= 0 or rng.random() < math.exp(-increase / temperature):
            result.accepted_moves += 1
            result.uphill_moves += int(increase > 0)
            current, current_energy = proposal, value
    result.visited_units = len(visited)
    for _, _, sizes in sorted(finalists, key=lambda item: (-item[0], item[1])):
        if time.perf_counter() >= deadline or result.calls >= call_limit:
            break
        refine(sizes)
    return result
