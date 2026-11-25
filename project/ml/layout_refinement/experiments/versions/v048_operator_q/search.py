"""Schedule bounded geometry neighborhoods before generating their candidates."""

from dataclasses import dataclass
import math
import time

import numpy as np

from project.ml.layout_refinement.geometry import check_layout
from ..v003_topology_ppo.ecbl import Incompatible
from ..v003_topology_ppo.environment import TopologyEnvironment
from ..v003_topology_ppo.search import SearchConfig
from ..v003_topology_ppo.sizing import evaluate_sizes
from ..v013_calibrated_quality.objective import CalibratedObjective
from .moves import KernelData, Metrics, best_insert, best_swap, energy, measure


OPERATORS = ("boundary", "grouping", "wire", "compact", "shape", "swap")
FEATURE_NAMES = (
    "blocks", "remaining", "remaining_trials", "energy", "wire_ratio", "area_ratio", "aspect",
    "boundary", "grouping", "mib", "utilization", "anchored",
) + tuple(
    f"{action}_{item}" for action in OPERATORS
    for item in ("eligible", "pressure", "used", "failures", "last_gain", "mean_gain")
)
REWARD_SCALE = 100.
MIN_GAIN = 1e-10


@dataclass(frozen=True)
class OperatorConfig:
    calls: int = 36
    trials_per_call: int = 128
    trial_budget: int = 2400
    targets: int = 3
    max_seconds: float = 3.
    root_lp: int = 4

    def __post_init__(self):
        counts = (self.calls, self.trials_per_call, self.trial_budget, self.targets, self.root_lp)
        if any(type(value) is not int or value < 0 for value in counts) or min(self.trials_per_call, self.targets) < 1:
            raise ValueError("invalid operator budget")
        if self.max_seconds < 0 or not math.isfinite(self.max_seconds):
            raise ValueError("invalid search time budget")


@dataclass(frozen=True)
class State:
    layout: np.ndarray
    metrics: Metrics
    mib: int
    energy: float
    pulls: np.ndarray
    failures: np.ndarray
    last_gain: np.ndarray
    total_gain: np.ndarray
    trials: int = 0

    @property
    def step(self):
        return int(self.pulls.sum())


@dataclass(frozen=True)
class Observation:
    features: np.ndarray
    mask: np.ndarray
    priorities: np.ndarray
    wire_targets: np.ndarray
    group_targets: np.ndarray
    mib_shapes: dict


@dataclass
class OperatorResult:
    layout: np.ndarray
    diagnostics: dict
    schema_version: str = "operator_q/v1"


class GeometrySearch:
    """One instance with fixed reference predictions and deterministic moves."""

    def __init__(self, problem, objective, config):
        self.problem, self.objective, self.config = problem, objective, config
        flags = problem.constraints
        n = problem.block_count
        clusters = flags[:, 3]
        self.group_links = (clusters[:, None] == clusters) & (clusters[:, None] > 0)
        pairs = np.argwhere(np.triu(self.group_links, k=1))
        self.mibs = [np.flatnonzero(flags[:, 2] == value) for value in np.unique(flags[:, 2]) if value]
        self.mib_members = {i: members for members in self.mibs for i in members}
        group_maximum = int((clusters > 0).sum() - len(np.unique(clusters[clusters > 0])))
        soft_maximum = max(1, group_maximum + int((flags[:, 4] > 0).sum())
                           + sum(len(members) - 1 for members in self.mibs))
        b2b, p2b = problem.b2b_connectivity, problem.p2b_connectivity
        a, b = b2b[:, :2].astype(np.int64).T
        p, i = p2b[:, :2].astype(np.int64).T
        pin_ids, pin_slots = np.unique(p, return_inverse=True)
        self.pin_points = problem.pins_pos[pin_ids]
        self.links = np.zeros((n, n + len(pin_ids)))
        np.add.at(self.links, (a, b), b2b[:, 2])
        np.add.at(self.links, (b, a), b2b[:, 2])
        np.fill_diagonal(self.links, 0.)
        np.add.at(self.links, (i, n + pin_slots), p2b[:, 2])
        self.weight = self.links.sum(axis=1)
        self.movable = flags[:, 1] == 0
        self.flexible = ~(flags[:, :2] > 0).any(axis=1)
        self.boundary = (flags[:, 4, None] & np.array([1, 2, 4, 8])) != 0
        # Use one contiguous signature across train, audit and warm-up.
        self.data = KernelData(flags[:, 4].copy(), np.ascontiguousarray(pairs), group_maximum,
                               a.copy(), b.copy(), b2b[:, 2].copy(), i.copy(),
                               problem.pins_pos[p], p2b[:, 2].copy(),
                               objective.wire_reference, objective.area_reference, soft_maximum)

    @staticmethod
    def _shape_key(shape):
        return tuple(round(float(size), 4) for size in shape)

    def _mib_count(self, layout):
        return sum(len({self._shape_key(shape) for shape in layout[members, 2:]}) - 1
                   for members in self.mibs)

    def start(self, layout):
        layout = np.array(layout, dtype=np.float64, order="C", copy=True)
        metrics = measure(layout, self.data)
        mib = self._mib_count(layout)
        n = len(OPERATORS)
        return State(layout, metrics, mib, energy(metrics, self.data, mib),
                     np.zeros(n, dtype=int), np.zeros(n, dtype=int), np.zeros(n), np.zeros(n))

    def _wire_targets(self, centers):
        points = np.concatenate((centers, self.pin_points), axis=0)
        desired = centers.copy()
        linked = self.weight > 0
        for axis in range(2):
            order = np.argsort(points[:, axis], kind="stable")
            cumulative = np.cumsum(self.links[:, order], axis=1)
            median = np.argmax(cumulative >= .5 * self.weight[:, None], axis=1)
            desired[linked, axis] = points[order[median[linked]], axis]
        return desired

    def _compatible_mib_shapes(self, state):
        proposals = {}
        if not state.mib:
            return proposals
        for members in self.mibs:
            shapes = state.layout[members, 2:]
            unique = {self._shape_key(shape): shape for shape in shapes}
            if len(unique) < 2:
                continue
            for i in members[self.flexible[members]]:
                existing = self._shape_key(state.layout[i, 2:])
                target = self.problem.area_targets[i]
                choices = [shape for key, shape in unique.items()
                           if key != existing and abs(shape.prod() / target - 1.) <= .0099]
                if choices:
                    proposals[i] = min(choices, key=lambda shape: np.abs(
                        np.log(shape / state.layout[i, 2:])).sum())
        return proposals

    def observe(self, state):
        r, m = state.layout, state.metrics
        n = len(r)
        scale = self.objective.scale
        centers = r[:, :2] + .5 * r[:, 2:]
        wire_targets = self._wire_targets(centers)
        wire_need = (np.abs(centers - wire_targets).sum(axis=1) * self.weight
                     / self.objective.wire_reference)
        far = r[:, :2] + r[:, 2:]
        distances = np.column_stack((r[:, 0] - m.low[0], m.high[0] - far[:, 0],
                                     m.high[1] - far[:, 1], r[:, 1] - m.low[1]))
        boundary_need = 1. + (distances * self.boundary).sum(axis=1) / scale
        boundary_need[~m.boundary_misses] = -1

        separate = self.group_links & (m.components[:, None] != m.components)
        separation = np.abs(centers[:, None] - centers[None]).sum(axis=2) / scale
        nearest = np.argmin(np.where(separate, separation, np.inf), axis=1)
        group_need = separate.any(axis=1) / (
            np.sqrt(np.bincount(m.components, minlength=n)[m.components])
            * (1. + separation[np.arange(n), nearest])
        )
        group_need[~separate.any(axis=1)] = -1
        frame_pressure = 1. / (1. + 10. * distances.min(axis=1) / scale)
        frame_pressure += .25 * np.abs(centers - (m.low + m.high) / 2).sum(axis=1) / scale
        priority = np.stack((boundary_need, group_need, wire_need, frame_pressure,
                             frame_pressure + wire_need, wire_need + .25 * frame_pressure))
        priority[2, self.weight == 0] = -1
        priority[:, ~self.movable] = -1
        priority[4, ~self.flexible | (self.problem.constraints[:, 2] != 0)] = -1
        mib_shapes = self._compatible_mib_shapes(state)
        for block in mib_shapes:
            priority[4, block] = 2.
        if self.movable.sum() < 2:
            priority[5] = -1
        eligible = (priority >= 0).sum(axis=1)
        mask = state.failures * self.config.targets < eligible
        mask &= state.step < self.config.calls and state.trials < self.config.trial_budget

        denominator = self.data.soft_maximum
        extent = np.maximum(m.high - m.low, 1e-12)
        common = [np.log1p(n), max(0, self.config.calls - state.step) / max(1, self.config.calls),
                  max(0, self.config.trial_budget - state.trials) / max(1, self.config.trial_budget),
                  state.energy, np.log1p(m.wire / self.objective.wire_reference),
                  np.log1p(m.area / self.objective.area_reference), np.log(extent[0] / extent[1]),
                  m.boundary_misses.sum() / denominator, m.grouping / denominator,
                  state.mib / denominator, min(1., r[:, 2:].prod(axis=1).sum() / m.area),
                  1. - self.movable.mean()]
        history = np.column_stack((
            eligible / n, np.maximum(0., priority.max(axis=1)),
            state.pulls / max(1, state.step), state.failures * self.config.targets / n,
            np.log1p(state.last_gain * REWARD_SCALE),
            np.log1p(state.total_gain * REWARD_SCALE / np.maximum(1, state.pulls)),
        ))
        features = np.array(common + history.ravel().tolist(), dtype=np.float32)
        return Observation(features, mask, priority, wire_targets, centers[nearest], mib_shapes)

    def _mib_after_shape(self, state, block, width, height):
        members = self.mib_members.get(block)
        if members is None:
            return state.mib
        others = {self._shape_key(state.layout[i, 2:]) for i in members if i != block}
        before = self._shape_key(state.layout[block, 2:])
        after = self._shape_key((width, height))
        return state.mib + int(after not in others) - int(before not in others)

    def transition(self, state, observation, action):
        if not observation.mask[action]:
            raise ValueError("unavailable operator")
        ranking = np.argsort(-observation.priorities[action], kind="stable")
        ranking = ranking[observation.priorities[action, ranking] >= 0]
        start = state.failures[action] * self.config.targets
        targets = ranking[start:start + self.config.targets]
        limit = min(self.config.trials_per_call, self.config.trial_budget - state.trials)
        if action == 5:
            candidate, trials, scored = self._swap(state, observation, targets, limit)
        else:
            candidate, trials = self._insert(state, observation, action, targets, limit)
            scored = trials
        next_state = state if candidate is None else self.start(candidate)
        gain = state.energy - next_state.energy
        accepted = gain > MIN_GAIN and check_layout(self.problem, next_state.layout).is_feasible
        pulls = state.pulls.copy()
        pulls[action] += 1
        last, total = state.last_gain.copy(), state.total_gain.copy()
        if accepted:
            failures = np.zeros_like(pulls)
        else:
            next_state, gain = state, 0.
            failures = state.failures.copy()
            failures[action] += 1
        last[action] = gain
        total[action] += gain
        return State(next_state.layout, next_state.metrics, next_state.mib, next_state.energy,
                     pulls, failures, last, total, state.trials + trials), REWARD_SCALE * gain, trials, scored

    def _swap(self, state, observation, targets, limit):
        centers = state.layout[:, :2] + .5 * state.layout[:, 2:]
        moves = {}
        for i in targets:
            distance = np.abs(centers - observation.wire_targets[i]).sum(axis=1)
            partners = np.argsort(distance, kind="stable")
            partners = partners[self.movable[partners] & (partners != i)][:8]
            for j in partners:
                moves[tuple(sorted((i, j)))] = None
        pairs = np.array(list(moves)[:limit], dtype=np.int64).reshape(-1, 2)
        layout = state.layout.copy()
        (i, j), scored = best_swap(layout, pairs, self.data, state.mib, state.energy)
        if i < 0:
            return None, len(pairs), scored
        layout[[i, j], :2] = layout[[j, i], :2]
        return layout, len(pairs), scored

    def _insert(self, state, observation, action, targets, limit):
        layout, m = state.layout.copy(), state.metrics
        order = np.argsort(layout[:, 0], kind="stable")
        best, winner, trials = state.energy, None, 0
        tasks = []
        for block in targets:
            width, height = layout[block, 2:]
            shapes = [(width, height)]
            if action == 4:
                if block in observation.mib_shapes:
                    shapes = [observation.mib_shapes[block]]
                else:
                    area = self.problem.area_targets[block]
                    shapes = [(width * ratio, area / (width * ratio)) for ratio in (.75, 1. / .75)]
            for w, h in shapes:
                tasks.append((block, w, h))
        for index, (block, width, height) in enumerate(tasks):
            remaining = limit - trials
            if remaining <= 0:
                break
            size = np.array([width, height])
            desired = observation.wire_targets[block] - size / 2
            if action == 1:
                desired = observation.group_targets[block] - size / 2
            elif action == 3:
                desired = .85 * ((m.low + m.high - size) / 2) + .15 * desired
            if action in (0, 4):
                left, right, top, bottom = self.boundary[block]
                if left or right:
                    desired[0] = m.low[0] if left else m.high[0] - width
                if bottom or top:
                    desired[1] = m.low[1] if bottom else m.high[1] - height
            candidate, value, used = best_insert(
                layout, block, width, height, np.maximum(0., desired), m.low, m.high,
                order, self.data, self._mib_after_shape(state, block, width, height),
                best, max(1, remaining // (len(tasks) - index)),
            )
            trials += used
            if value < best:
                best, winner = value, (block, candidate)
        if winner is None:
            return None, trials
        layout[winner[0]] = winner[1]
        return layout, trials


def control_action(name, state, observation, config):
    """Both controls decide without evaluating a future layout."""
    if name == "cycle":
        # Start with boundary, then move through the enabled list each round.
        values = -((np.arange(len(OPERATORS)) - state.step) % len(OPERATORS))
    elif name == "adaptive":
        # Online gain estimate plus a small, fixed exploration bonus.
        rate = state.total_gain / np.maximum(1, state.pulls)
        values = rate + .02 * np.sqrt(np.log(2. + state.step) / (1. + state.pulls))
        values /= 1. + state.failures * config.targets / len(state.layout)
    else:
        raise ValueError(f"unknown control {name}")
    return int(np.argmax(np.where(observation.mask, values, -np.inf)))


class OperatorRefiner:
    def __init__(self, reference_model, policy=None):
        self.reference_model, self.policy = reference_model, policy

    def prepare(self, problem, initial, config, deadline, seed):
        if initial.schema_version != 1:
            raise ValueError("expected InitialPlacement v1")
        layout = np.array(initial.layout, dtype=np.float64, order="C", copy=True)
        if not check_layout(problem, layout).is_feasible:
            raise ValueError("operator search requires a hard-feasible initial placement")
        objective = CalibratedObjective(problem, self.reference_model)
        search = GeometrySearch(problem, objective, config)
        base = search.start(layout)
        state, lp_calls = base, 0
        if (config.root_lp and config.calls and config.trial_budget and search.movable.any()
                and time.perf_counter() < deadline):
            sizing = SearchConfig(size_trials=config.root_lp)
            try:
                env = TopologyEnvironment(problem, layout, sizing.extend_factor, initial.topology)
            except Incompatible:
                return search, base, state, lp_calls
            env.objective = objective
            result = evaluate_sizes(env, env.initial, sizing, config.root_lp,
                                    min(deadline, time.perf_counter() + 1.),
                                    .25, seed)
            lp_calls = result.lp_calls
            if result.layout is not None:
                candidate = search.start(result.layout)
                if candidate.energy < base.energy and check_layout(problem, candidate.layout).is_feasible:
                    state = candidate
        return search, base, state, lp_calls

    def refine(self, problem, initial, config=OperatorConfig(), *, control=None, seed=0):
        started = time.perf_counter()
        if not problem.block_count:
            return OperatorResult(np.empty((0, 4)), {"stop": "empty", "lp_calls": 0})
        deadline = started + config.max_seconds
        search, base, state, lp_calls = self.prepare(problem, initial, config, deadline, seed)
        after_root = state.energy
        scored = accepted = 0
        stop = "calls"
        while state.step < config.calls:
            if state.trials >= config.trial_budget:
                stop = "trials"
                break
            if time.perf_counter() >= deadline:
                stop = "time"
                break
            observation = search.observe(state)
            if not observation.mask.any():
                stop = "exhausted"
                break
            if control is not None or self.policy is None:
                action = control_action(control or "adaptive", state, observation, config)
            else:
                action = self.policy.choose(observation.features, observation.mask)
            state, gain, _, evaluated = search.transition(state, observation, action)
            scored += evaluated
            accepted += int(gain > 0.)
        return OperatorResult(state.layout, {
            "objective_id": search.objective.objective_id,
            "initial_energy": base.energy, "after_root_energy": after_root, "best_energy": state.energy,
            "steps": state.step, "trials": state.trials, "scored": scored, "accepted": accepted,
            "operator_calls": dict(zip(OPERATORS, state.pulls.tolist())),
            "operator_gains": dict(zip(OPERATORS, state.total_gain.tolist())),
            "lp_calls": lp_calls, "stop": stop, "seconds": time.perf_counter() - started,
        })
