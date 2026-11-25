"""Prioritize complete sizing passes under the shared inference budget."""

import math
import time

import numpy as np

from ..v001_lp_geometry.contracts import array_copy
from ..v001_lp_geometry.objective import InputObjective
from ..v002_fixed_rooms.checks import check_layout
from ..v003_topology_ppo.ecbl import Incompatible
from ..v003_topology_ppo.environment import TopologyEnvironment
from ..v003_topology_ppo.search import InitialPlacement, SearchResult
from ..v006_annealed_sizing.search import AnnealedTopologyRefiner
from ..v006_annealed_sizing.sizing import evaluate_sizes
from ..v007_annealed_reward_ppo.checkpoint import load_refiner


class SizingFirstRefiner(AnnealedTopologyRefiner):
    @classmethod
    def from_adapted_checkpoint(cls, path):
        refiner = load_refiner(path)
        return cls(refiner.policy, refiner.config, annealing=refiner.annealing)

    def refine(self, problem, initial, budget):
        started = time.perf_counter()
        deadline = started + budget.max_seconds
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
        stats = dict.fromkeys(("units", "visited_units", "scored_proposals", "accepted_moves", "uphill_moves"), 0)
        passes = []
        result.diagnostics.update(annealing=stats, sizing_passes=passes)

        def finish(reason):
            result.stop_reason = reason
            if reason.startswith(("max_", "insufficient_")):
                result.status = "budget_exhausted"
            elif not result.feasible_endpoints and result.best_cost == result.initial_cost:
                result.status = "initial_only"
            result.elapsed_seconds = time.perf_counter() - started
            return result

        if min(budget.max_seconds, budget.max_geometry_calls, budget.geometry_max_seconds) == 0:
            return finish("zero_budget")
        if problem.block_count == 0 or problem.constraints[:, 1].all():
            return finish("no_legal_candidate")
        try:
            env = TopologyEnvironment(problem, layout, self.config.extend_factor, initial.topology)
        except Incompatible as exc:
            result.diagnostics["reason"] = str(exc)
            return finish("unrepresentable_initial")
        if time.perf_counter() >= deadline:
            return finish("max_seconds")
        result.diagnostics.update(encoding="ecbl/v1", slots=len(env.initial.topology.order),
                                  initial_active_rooms=env.initial.topology.active_count)
        state = env.initial
        profile_calls = self.annealing.lp_trials if (~problem.constraints[:, :2].any(axis=1)).any() else 1

        def evaluate(state, role, reserved_seconds):
            began = time.perf_counter()
            available = deadline - began
            if available <= 0 or (reserved_seconds is not None and available < reserved_seconds):
                return None
            calls = min(profile_calls, budget.max_geometry_calls - result.geometry_calls)
            outcome = evaluate_sizes(env, state, self.config, self.annealing, calls, deadline,
                                     budget.geometry_max_seconds, budget.seed + result.steps)
            seconds = time.perf_counter() - began
            result.evaluations += 1
            result.geometry_calls += outcome.calls
            result.lp_calls += outcome.lp_calls
            result.size_trials += outcome.trials
            result.failed_trials += outcome.failures
            for key in stats:
                stats[key] += getattr(outcome, key)
            if outcome.failure_reasons:
                reasons = result.diagnostics.setdefault("failure_reasons", {})
                for reason, count in outcome.failure_reasons.items():
                    reasons[reason] = reasons.get(reason, 0) + count
            if outcome.last_error:
                result.diagnostics["last_geometry_error"] = outcome.last_error
            scored = outcome.layout is not None
            improved = scored and outcome.cost < result.best_cost - 1e-12
            if improved:
                result.best_cost, result.layout = outcome.cost, outcome.layout.copy()
            passes.append(dict(role=role, steps=result.steps, allotted_seconds=available,
                               reserved_seconds=reserved_seconds, seconds=seconds,
                               call_limit=calls, size_trials=outcome.trials,
                               lp_calls=outcome.lp_calls, scored=scored, improved=improved))
            return seconds, scored, improved

        initial_pass = evaluate(state, "initial", None)
        if initial_pass is None:
            return finish("max_seconds")
        reserve = initial_pass[0]
        result.diagnostics["initial_sized_cost"] = result.best_cost
        rng = np.random.default_rng(budget.seed)
        stale = 0
        move_seconds = 0.
        length = self.config.steps_per_episode
        while True:
            now = time.perf_counter()
            if now >= deadline:
                return finish("max_seconds")
            if result.steps >= budget.max_steps:
                return finish("max_steps")
            if result.episodes >= budget.max_episodes:
                return finish("max_episodes")
            if budget.max_geometry_calls - result.geometry_calls < profile_calls:
                return finish("insufficient_geometry_calls")
            move_deadline = deadline - reserve
            if now >= move_deadline:
                return finish("insufficient_sizing_time")

            first_step = result.steps
            endpoint = min(first_step + length, budget.max_steps)
            truncated = None
            while result.steps < endpoint:
                move_started = time.perf_counter()
                if move_started + move_seconds >= move_deadline:
                    truncated = "insufficient_sizing_time"
                    break
                obs, moves, options = env.choices(state, result.steps, length, self.config.candidate_limit,
                                                   rng, lambda: time.perf_counter() >= move_deadline)
                if time.perf_counter() >= move_deadline:
                    truncated = "insufficient_sizing_time"
                    break
                if not options:
                    truncated = "no_legal_candidate"
                    break
                action, _, _ = self.policy.choose(obs, moves, rng)
                move_finished = time.perf_counter()
                if move_finished >= move_deadline:
                    truncated = "insufficient_sizing_time"
                    break
                move_seconds = max(move_seconds, move_finished - move_started)
                _, state = options[action]
                result.steps += 1

            if time.perf_counter() >= deadline:
                return finish("max_seconds")
            if result.steps == first_step:
                return finish(truncated)
            endpoint_pass = evaluate(state, "endpoint", reserve)
            if endpoint_pass is None:
                return finish("insufficient_sizing_time")
            seconds, scored, improved = endpoint_pass
            reserve = max(reserve, seconds)
            result.episodes += 1
            result.feasible_endpoints += int(scored)
            if scored:
                stale = 0 if improved else stale + 1
            if time.perf_counter() >= deadline:
                return finish("max_seconds")
            if truncated:
                return finish(truncated)
            if self.config.patience and stale >= self.config.patience:
                return finish("stagnation")
