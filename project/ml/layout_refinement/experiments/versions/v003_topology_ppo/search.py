"""Dense training rewards and endpoint-only inference on one continuing ECBL trajectory."""

from dataclasses import dataclass, field
import math
import time

import numpy as np

from .ecbl import Incompatible
from .environment import TopologyEnvironment
from .ppo import Policy, Transition
from .sizing import evaluate_sizes
from ..v001_lp_geometry.contracts import array_copy
from ..v001_lp_geometry.objective import InputObjective
from ..v002_fixed_rooms.checks import check_layout


def _integer(value, minimum):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= minimum


@dataclass(frozen=True)
class SearchConfig:
    steps_per_episode: int = 8
    patience: int = 4  # zero disables endpoint stagnation stopping
    candidate_limit: int = 8
    size_trials: int = 5
    z_step: float = math.log(1.25)
    extend_factor: float = 2.
    failure_penalty: float = 1.

    def __post_init__(self):
        if (not all(_integer(i, 1) for i in (self.steps_per_episode, self.candidate_limit,
                                               self.size_trials)) or not _integer(self.patience, 0)):
            raise ValueError("invalid round length, candidate count, trial count or patience")
        if (not math.isfinite(self.z_step) or self.z_step <= 0
                or not math.isfinite(self.extend_factor) or self.extend_factor < 1
                or not math.isfinite(self.failure_penalty) or self.failure_penalty <= 0):
            raise ValueError("invalid shape step, ECBL factor or failure penalty")


@dataclass(frozen=True)
class SearchBudget:
    max_steps: int = 64
    max_geometry_calls: int = 400
    max_seconds: float = 10.
    geometry_max_seconds: float = 1.
    seed: int = 0
    max_episodes: int = 8

    def __post_init__(self):
        if not all(_integer(i, 0) for i in (self.max_steps, self.max_episodes,
                                             self.max_geometry_calls, self.seed)):
            raise ValueError("step, episode and geometry limits and seed must be nonnegative integers")
        if not all(math.isfinite(t) and t >= 0 for t in (self.max_seconds, self.geometry_max_seconds)):
            raise ValueError("time budgets must be finite and nonnegative")


@dataclass
class InitialPlacement:
    layout: object
    producer: dict = field(default_factory=dict)
    topology: object = None
    schema_version: int = 1


@dataclass
class SearchResult:
    layout: np.ndarray
    initial_cost: float
    best_cost: float
    objective_id: str
    status: str = "completed"
    stop_reason: str = ""
    steps: int = 0
    episodes: int = 0
    evaluations: int = 0
    geometry_calls: int = 0
    lp_calls: int = 0
    size_trials: int = 0
    failed_trials: int = 0
    feasible_endpoints: int = 0
    elapsed_seconds: float = 0.
    diagnostics: dict = field(default_factory=dict)
    schema_version: int = 3


class TopologyRefiner:
    def __init__(self, policy, config=None):
        self.policy = policy
        self.config = SearchConfig() if config is None else config

    @classmethod
    def from_checkpoint(cls, path, config=None):
        policy = Policy.load(path)
        if config is None:
            config = SearchConfig(**policy.metadata.get("search_config", {}))
        return cls(policy, config)

    def refine(self, problem, initial, budget):
        return self._run(problem, initial, budget, False, None)[0]

    def collect(self, problem, initial, budget, sample_steps=None):
        """Return the search result, on-policy transitions, and truncation bootstrap."""
        if sample_steps is not None and not _integer(sample_steps, 1):
            raise ValueError("sample_steps must be a positive integer")
        return self._run(problem, initial, budget, True, sample_steps)

    def _run(self, problem, initial, budget, training, sample_steps):
        started = time.perf_counter()
        deadline = started + budget.max_seconds
        config = self.config
        if isinstance(initial, dict):
            initial = InitialPlacement(**initial)
        if not isinstance(initial, InitialPlacement) or initial.schema_version != 1:
            raise ValueError("expected the stage-one InitialPlacement v1 handoff")
        layout = array_copy(initial.layout)
        if problem.block_count == 0 and not layout.size:
            layout = layout.reshape(0, 4)
        if not check_layout(problem, layout).is_feasible:
            raise ValueError("stage-one initial layout must be hard-legal")
        objective = InputObjective(problem)
        cost = objective.measure(layout)[0]
        if not math.isfinite(cost):
            raise ValueError("stage-one initial cost must be finite")
        result = SearchResult(layout.copy(), cost, cost, objective.objective_id)
        path = []
        bootstrap = 0.

        def finish(reason):
            result.stop_reason = reason
            if reason.startswith("max_"):
                result.status = "budget_exhausted"
            elif reason == "zero_budget" or not result.feasible_endpoints:
                result.status = "initial_only"
            result.elapsed_seconds = time.perf_counter() - started
            return result, path, bootstrap

        def limit():
            if time.perf_counter() >= deadline:
                return "max_seconds"
            if result.geometry_calls >= budget.max_geometry_calls:
                return "max_geometry_calls"
            if result.steps >= budget.max_steps:
                return "max_steps"
            if result.episodes >= budget.max_episodes:
                return "max_episodes"
            return ""

        def evaluate(state):
            remaining = budget.max_geometry_calls - result.geometry_calls
            e = evaluate_sizes(env, state, config, remaining, deadline, budget.geometry_max_seconds,
                               budget.seed + result.geometry_calls)
            result.evaluations += 1
            result.geometry_calls += e.calls
            result.lp_calls += e.lp_calls
            result.size_trials += e.trials
            result.failed_trials += e.failures
            if e.failure_reasons:
                reasons = result.diagnostics.setdefault("failure_reasons", {})
                for reason, count in e.failure_reasons.items():
                    reasons[reason] = reasons.get(reason, 0) + count
            if e.last_error:
                result.diagnostics["last_geometry_error"] = e.last_error
            return e

        stale = 0

        def checkpoint(e):
            nonlocal stale
            result.episodes += 1
            stale += 1
            if e.layout is not None:
                result.feasible_endpoints += 1
                if e.cost < result.best_cost - 1e-12:
                    result.best_cost, result.layout = e.cost, e.layout.copy()
                    stale = 0

        if min(budget.max_seconds, budget.geometry_max_seconds, budget.max_steps,
               budget.max_episodes, budget.max_geometry_calls) == 0:
            return finish("zero_budget")
        if problem.block_count < 2 or problem.constraints[:, 1].all():
            return finish("no_legal_candidate")
        try:
            env = TopologyEnvironment(problem, layout, config.extend_factor, initial.topology)
        except Incompatible as exc:
            result.diagnostics["reason"] = str(exc)
            return finish("unrepresentable_initial")
        state = env.initial
        result.diagnostics.update(encoding="ecbl/v1", slots=len(state.topology.order),
                                  effective_extend_factor=len(state.topology.order)/problem.block_count,
                                  initial_active_rooms=state.topology.active_count)
        rng = np.random.default_rng(budget.seed)
        previous = None
        if training and not limit():
            previous = evaluate(state)
        pending = False
        while not (reason := limit()):
            obs, moves, options = env.choices(state, result.steps, config.steps_per_episode,
                                               config.candidate_limit, rng,
                                               lambda: time.perf_counter() >= deadline)
            if time.perf_counter() >= deadline:
                return finish("max_seconds")
            if not options:
                if pending:
                    checkpoint(previous if training else evaluate(state))
                return finish(limit() or "no_legal_candidate")
            action, logp, value = self.policy.choose(obs, moves, rng)
            if time.perf_counter() >= deadline:
                return finish("max_seconds")
            _, state = options[action]  # the sole topology state transition in either mode
            result.steps += 1
            pending = True
            endpoint = result.steps % config.steps_per_episode == 0 or result.steps == budget.max_steps
            if training or endpoint:
                current = evaluate(state)
                if training:
                    reward = -config.failure_penalty if current.layout is None else 0.
                    if current.layout is not None and previous.layout is not None:
                        reward = previous.cost - current.cost
                    path.append(Transition(obs, moves, action, logp, value, reward))
                    previous = current
                if endpoint:
                    checkpoint(current)
                    pending = False
            if reason := limit():
                break
            if endpoint and config.patience and stale >= config.patience:
                return finish("stagnation")
            if training and sample_steps is not None and result.steps >= sample_steps:
                phase = (result.steps % config.steps_per_episode) / config.steps_per_episode
                bootstrap = self.policy.value(env.features(state, phase))
                return finish("rollout_truncated")
        return finish(reason)
