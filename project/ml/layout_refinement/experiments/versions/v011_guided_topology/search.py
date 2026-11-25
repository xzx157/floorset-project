"""Bounded policy-guided topology screening followed by a small sizing shortlist."""

from dataclasses import dataclass, field
import math
import time

import numpy as np

from ..v001_lp_geometry.contracts import array_copy
from ..v001_lp_geometry.objective import InputObjective
from ..v002_fixed_rooms.checks import check_layout
from ..v003_topology_ppo.ecbl import Incompatible
from ..v003_topology_ppo.search import InitialPlacement, SearchConfig
from ..v006_annealed_sizing.sizing import AnnealingConfig, evaluate_sizes
from ..v010_soft_observation.policy import Policy
from .environment import GuidedEnvironment


def integer(value, minimum=0):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= minimum


@dataclass(frozen=True)
class GuidedSearchConfig:
    candidate_pool: int = 64
    frontier_limit: int = 128
    children_per_expansion: int = 8
    policy_children: int = 2
    policy_expand_every: int = 4
    guided_swaps: int = 32
    finalists: int = 6
    max_depth: int = 128
    search_fraction: float = .45
    use_policy: bool = True

    def __post_init__(self):
        for name in ("candidate_pool", "frontier_limit", "children_per_expansion", "policy_expand_every", "finalists", "max_depth"):
            if not integer(getattr(self, name), 1):
                raise ValueError(f"{name} must be a positive integer")
        if (not integer(self.policy_children) or self.policy_children > self.children_per_expansion
                or not integer(self.guided_swaps) or not 0 <= self.search_fraction < 1
                or not isinstance(self.use_policy, bool)):
            raise ValueError("invalid policy allocation, proposal count or search fraction")


@dataclass(frozen=True)
class GuidedSearchBudget:
    max_topology_trials: int = 16384
    max_fast_scores: int = 4096
    max_expansions: int = 256
    max_sizing_evaluations: int = 7
    max_geometry_calls: int = 400
    max_seconds: float = 10.
    geometry_max_seconds: float = 1.
    seed: int = 0

    def __post_init__(self):
        for name in ("max_topology_trials", "max_fast_scores", "max_expansions", "max_sizing_evaluations", "max_geometry_calls", "seed"):
            if not integer(getattr(self, name)):
                raise ValueError(f"{name} must be a nonnegative integer")
        if not all(math.isfinite(t) and t >= 0 for t in (self.max_seconds, self.geometry_max_seconds)):
            raise ValueError("time budgets must be finite and nonnegative")


@dataclass
class GuidedSearchResult:
    layout: np.ndarray
    initial_cost: float
    best_cost: float
    objective_id: str
    topology_trials: int = 0
    fast_scores: int = 0
    unique_topologies: int = 0
    expansions: int = 0
    sizing_evaluations: int = 0
    geometry_calls: int = 0
    lp_calls: int = 0
    size_trials: int = 0
    elapsed_seconds: float = 0.
    status: str = "completed"
    stop_reason: str = ""
    diagnostics: dict = field(default_factory=dict)
    schema_version: int = 4


class GuidedTopologyRefiner:
    def __init__(self, policy, config=None, *, geometry_config=None, annealing=None):
        if policy.format != Policy.format:
            raise ValueError("guided search requires an ecbl_ppo/v2 actor prior")
        self.policy = policy
        self.config = GuidedSearchConfig() if config is None else config
        self.geometry_config = SearchConfig() if geometry_config is None else geometry_config
        self.annealing = AnnealingConfig(initial_temperature=1e-9, final_temperature=1e-9) if annealing is None else annealing

    @classmethod
    def from_checkpoint(cls, path, config=None):
        policy = Policy.load(path)
        if policy.metadata.get("reward_evaluator") != "v006_annealed_sizing":
            raise ValueError("expected a checkpoint with the v006 geometry configuration")
        return cls(policy, config, geometry_config=SearchConfig(**policy.metadata["search_config"]),
                   annealing=AnnealingConfig(**policy.metadata["annealing_config"]))

    def _children(self, candidates):
        count = min(self.config.children_per_expansion, len(candidates))
        quality = sorted(candidates, key=lambda n: n.snapshot.cost)
        policy_count = min(count, self.config.policy_children) if self.config.use_policy else 0
        chosen = quality[:count - policy_count]
        for node in sorted(candidates, key=lambda n: (-n.prior, n.snapshot.cost)) + quality:
            if len(chosen) == count:
                break
            if node not in chosen:
                chosen.append(node)
        return chosen

    def _trim(self, frontier):
        if len(frontier) <= self.config.frontier_limit:
            return frontier
        count = self.config.frontier_limit
        keep_policy = min(count // 8, len(frontier)) if self.config.use_policy else 0
        nodes = list(frontier.values())
        keep = sorted(nodes, key=lambda n: n.snapshot.cost)[:count - keep_policy]
        for node in sorted(nodes, key=lambda n: (-n.prior, n.snapshot.cost)):
            if len(keep) == count:
                break
            if node not in keep:
                keep.append(node)
        return {node.topology: node for node in keep}

    def _shortlist(self, env, limit):
        if limit <= 0:
            return []
        ordered = sorted((n for n in env.cache.values() if n is not env.root), key=lambda n: n.snapshot.cost)
        quality_count = max(0, limit - int(self.config.use_policy))
        chosen, signatures = [], set()
        for node in ordered:
            if len(chosen) >= quality_count:
                break
            signature = np.round(node.raw, 8).tobytes()
            if signature not in signatures:
                chosen.append(node)
                signatures.add(signature)
            if len(chosen) >= quality_count:
                break
        if self.config.use_policy:
            near = ordered[:max(limit * 4, limit)]
            for node in sorted(near, key=lambda n: (-n.prior, n.snapshot.cost)):
                if node not in chosen and np.round(node.raw, 8).tobytes() not in signatures:
                    chosen.append(node)
                    break
        for node in ordered:
            if len(chosen) >= limit:
                break
            if node not in chosen:
                chosen.append(node)
        return chosen[:limit]

    def refine(self, problem, initial, budget=None):
        budget = GuidedSearchBudget() if budget is None else budget
        if not isinstance(budget, GuidedSearchBudget):
            raise ValueError("use GuidedSearchBudget for the v4 counters")
        started = time.perf_counter()
        deadline = started + budget.max_seconds
        if isinstance(initial, dict):
            initial = InitialPlacement(**initial)
        if not isinstance(initial, InitialPlacement) or initial.schema_version != 1:
            raise ValueError("expected InitialPlacement v1")
        layout = array_copy(initial.layout)
        if problem.block_count == 0 and not layout.size:
            layout = layout.reshape(0, 4)
        if not check_layout(problem, layout).is_feasible:
            raise ValueError("stage-one layout must be hard-legal")
        objective = InputObjective(problem)
        cost = objective.measure(layout)[0]
        result = GuidedSearchResult(layout.copy(), cost, cost, objective.objective_id)
        result.diagnostics.update(fast_score="raw_input_objective", actor_used=self.config.use_policy,
                                  critic_used=False, sizing_passes=[], pool_sizes=[])
        env = None

        def finish(reason):
            if env is not None:
                result.topology_trials = env.counts["topology_trials"]
                result.fast_scores = env.counts["fast_scores"]
                result.unique_topologies = len(env.cache)
                result.diagnostics.update(cache_hits=env.counts["duplicates"], invalid_topologies=env.counts["invalid"],
                                          proposal_sources=dict(env.sources), max_depth=max(n.depth for n in env.cache.values()))
            result.stop_reason = reason
            if reason.startswith(("max_", "insufficient_")):
                result.status = "budget_exhausted"
            elif not result.sizing_evaluations:
                result.status = "initial_only"
            result.elapsed_seconds = time.perf_counter() - started
            return result

        if min(budget.max_seconds, budget.geometry_max_seconds, budget.max_geometry_calls, budget.max_sizing_evaluations) == 0:
            return finish("zero_budget")
        if problem.block_count == 0 or problem.constraints[:, 1].all():
            return finish("no_legal_candidate")
        try:
            env = GuidedEnvironment(problem, layout, self.geometry_config.extend_factor, initial.topology)
        except (Incompatible, ValueError) as exc:
            result.diagnostics["initial_error"] = str(exc)
            return finish("unrepresentable_initial")

        def evaluate(state, role, node=None):
            began = time.perf_counter()
            available = deadline - began
            calls = budget.max_geometry_calls - result.geometry_calls
            if available <= 0 or calls <= 0 or result.sizing_evaluations >= budget.max_sizing_evaluations:
                return None
            outcome = evaluate_sizes(env, state, self.geometry_config, self.annealing, calls, deadline,
                                     budget.geometry_max_seconds,
                                     budget.seed + result.sizing_evaluations * self.geometry_config.steps_per_episode)
            elapsed = time.perf_counter() - began
            result.sizing_evaluations += 1
            result.geometry_calls += outcome.calls
            result.lp_calls += outcome.lp_calls
            result.size_trials += outcome.trials
            valid = outcome.layout is not None and check_layout(problem, outcome.layout).is_feasible
            improved = valid and outcome.cost < result.best_cost - 1e-12
            if improved:
                result.best_cost, result.layout = outcome.cost, outcome.layout.copy()
            result.diagnostics["sizing_passes"].append(dict(
                role=role, fast_cost=node.snapshot.cost if node else None, depth=node.depth if node else 0,
                prior=node.prior if node else None, seconds=elapsed, available_seconds=available,
                size_trials=outcome.trials, lp_calls=outcome.lp_calls, feasible=bool(valid), improved=bool(improved),
                optimized_cost=outcome.cost if valid else None, failure_reasons=outcome.failure_reasons))
            return elapsed

        reserve = evaluate(env.legacy.initial, "initial")
        result.diagnostics["initial_sized_cost"] = result.best_cost
        if reserve is None or time.perf_counter() >= deadline:
            return finish("max_seconds")
        if result.sizing_evaluations >= budget.max_sizing_evaluations:
            return finish("max_sizing_evaluations")
        screening_started = time.perf_counter()
        screen_deadline = screening_started + self.config.search_fraction * max(0., deadline - screening_started)
        frontier = {env.root.topology: env.root}
        rng = np.random.default_rng(budget.seed)
        screening_stop = "frontier_empty"
        while frontier:
            if time.perf_counter() >= screen_deadline:
                screening_stop = "screening_time"
                break
            limits = ((result.expansions >= budget.max_expansions, "max_expansions"),
                      (env.counts["topology_trials"] >= budget.max_topology_trials, "max_topology_trials"),
                      (env.counts["fast_scores"] >= budget.max_fast_scores, "max_fast_scores"))
            hit = next((name for reached, name in limits if reached), None)
            if hit:
                screening_stop = hit
                break
            if self.config.use_policy and result.expansions % self.config.policy_expand_every == self.config.policy_expand_every - 1:
                parent = min(frontier.values(), key=lambda n: (-n.prior, n.snapshot.cost, n.depth))
            else:
                parent = min(frontier.values(), key=lambda n: (n.snapshot.cost, n.depth))
            frontier.pop(parent.topology)
            if parent.depth >= self.config.max_depth:
                continue
            candidates, actions = env.candidates(parent, self.config.candidate_pool, self.config.guided_swaps,
                                                  budget.max_topology_trials, budget.max_fast_scores, rng,
                                                  lambda: time.perf_counter() >= screen_deadline)
            result.expansions += 1
            result.diagnostics["pool_sizes"].append(len(candidates))
            if candidates and self.config.use_policy:
                _, scores, _ = self.policy.distribution(env.move_features(
                    parent, candidates, actions, self.geometry_config.steps_per_episode))
                order = np.argsort(-scores, kind="stable")
                for rank, index in enumerate(order):
                    candidates[index].prior = 1 - rank / max(1, len(candidates) - 1) if np.ptp(scores) > 1e-12 else .5
            frontier.update((n.topology, n) for n in self._children(candidates))
            frontier = self._trim(frontier)
        result.diagnostics.update(screening_stop_reason=screening_stop,
                                  screening_seconds=time.perf_counter() - screening_started)
        shortlist = self._shortlist(env, min(self.config.finalists, max(0, budget.max_sizing_evaluations - result.sizing_evaluations)))
        result.diagnostics["shortlist_size"] = len(shortlist)
        for node in shortlist:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return finish("max_seconds")
            if remaining < reserve * 1.05:
                return finish("insufficient_sizing_time")
            if result.geometry_calls >= budget.max_geometry_calls:
                return finish("max_geometry_calls")
            elapsed = evaluate(env.state(node), "finalist", node)
            if elapsed is None:
                break
            reserve = max(reserve, elapsed)
        return finish("max_seconds" if time.perf_counter() >= deadline else "completed")
