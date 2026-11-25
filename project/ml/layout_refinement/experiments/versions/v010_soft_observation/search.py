"""v006 training semantics with complete v2 soft observations."""

import math
import time

import numpy as np

from ..v001_lp_geometry.contracts import array_copy
from ..v001_lp_geometry.objective import InputObjective
from ..v002_fixed_rooms.checks import check_layout
from ..v003_topology_ppo.ecbl import Incompatible
from .environment import MOVE_FEATURES, OBSERVATION_SCHEMA, STATE_FEATURES, TopologyEnvironment
from .policy import Policy, Transition
from ..v003_topology_ppo.search import InitialPlacement, SearchConfig, SearchResult, TopologyRefiner
from ..v006_annealed_sizing.sizing import AnnealingConfig, evaluate_sizes


class AnnealedTopologyRefiner(TopologyRefiner):
    def __init__(self, policy, config=None, *, annealing=None):
        if policy.format != Policy.format:
            raise ValueError("v010 requires a v2 policy; migrate v1 explicitly")
        super().__init__(policy, config)
        self.annealing = AnnealingConfig() if annealing is None else annealing

    @classmethod
    def from_checkpoint(cls, path, config=None, *, annealing=None):
        policy = Policy.load(path)
        if policy.metadata.get("reward_evaluator") != "v006_annealed_sizing":
            raise ValueError("expected a checkpoint trained with the v006 reward evaluator")
        if annealing is None:
            annealing = AnnealingConfig(**policy.metadata["annealing_config"])
        if config is None:
            config = SearchConfig(**policy.metadata.get("search_config", {}))
        return cls(policy, config, annealing=annealing)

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
        result.diagnostics.update(observation_schema=OBSERVATION_SCHEMA,
                                  state_features=len(STATE_FEATURES), move_features=len(MOVE_FEATURES))
        path = []
        bootstrap = 0.
        round_length = config.steps_per_episode
        horizon = min(budget.max_steps, round_length * budget.max_episodes)
        if training and sample_steps is not None:
            horizon = min(horizon, sample_steps)
        evaluations = 1 + (horizon if training else (horizon + round_length - 1) // round_length)

        def finish(reason):
            result.stop_reason = reason
            if reason.startswith("max_"):
                result.status = "budget_exhausted"
            elif not result.feasible_endpoints and result.best_cost == result.initial_cost:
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

        sizing_stats = dict.fromkeys(("units", "visited_units", "scored_proposals",
                                      "accepted_moves", "uphill_moves"), 0)
        result.diagnostics["annealing"] = sizing_stats

        def evaluate(state):
            remaining_calls = budget.max_geometry_calls - result.geometry_calls
            remaining_evaluations = max(1, evaluations - result.evaluations)
            now = time.perf_counter()
            local_deadline = now + (deadline - now) / remaining_evaluations
            e = evaluate_sizes(env, state, config, self.annealing, remaining_calls,
                               local_deadline, budget.geometry_max_seconds, budget.seed + result.steps)
            result.evaluations += 1
            result.geometry_calls += e.calls
            result.lp_calls += e.lp_calls
            result.size_trials += e.trials
            result.failed_trials += e.failures
            for key in sizing_stats:
                sizing_stats[key] += getattr(e, key)
            if e.failure_reasons:
                reasons = result.diagnostics.setdefault("failure_reasons", {})
                for reason, count in e.failure_reasons.items():
                    reasons[reason] = reasons.get(reason, 0) + count
            if e.last_error:
                result.diagnostics["last_geometry_error"] = e.last_error
            return e

        def consider(e):
            if e.layout is not None and e.cost < result.best_cost - 1e-12:
                result.best_cost, result.layout = e.cost, e.layout.copy()
                return True
            return False

        stale = 0

        def checkpoint(e):
            nonlocal stale
            result.episodes += 1
            result.feasible_endpoints += int(e.layout is not None)
            stale = 0 if consider(e) else stale + 1

        if min(budget.max_seconds, budget.geometry_max_seconds, horizon, budget.max_geometry_calls) == 0:
            return finish("zero_budget")
        if problem.block_count == 0 or problem.constraints[:, 1].all():
            return finish("no_legal_candidate")
        try:
            env = TopologyEnvironment(problem, layout, config.extend_factor, initial.topology)
        except Incompatible as exc:
            result.diagnostics["reason"] = str(exc)
            return finish("unrepresentable_initial")
        state = env.initial
        result.diagnostics.update(encoding="ecbl/v1", slots=len(state.topology.order),
                                  effective_extend_factor=len(state.topology.order) / problem.block_count,
                                  initial_active_rooms=state.topology.active_count)
        rng = np.random.default_rng(budget.seed)
        previous = evaluate(state)
        consider(previous)
        pending = False
        while not (reason := limit()):
            obs, moves, options = env.choices(state, result.steps, round_length, config.candidate_limit,
                                               rng, lambda: time.perf_counter() >= deadline)
            if time.perf_counter() >= deadline:
                return finish("max_seconds")
            if not options:
                if pending:
                    checkpoint(previous if training else evaluate(state))
                return finish(limit() or "no_legal_candidate")
            action, logp, value = self.policy.choose(obs, moves, rng)
            if time.perf_counter() >= deadline:
                return finish("max_seconds")
            _, state = options[action]
            result.steps += 1
            pending = True
            endpoint = result.steps % round_length == 0 or result.steps == budget.max_steps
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
                phase = (result.steps % round_length) / round_length
                bootstrap = self.policy.value(env.features(state, phase))
                return finish("rollout_truncated")
        return finish(reason)
