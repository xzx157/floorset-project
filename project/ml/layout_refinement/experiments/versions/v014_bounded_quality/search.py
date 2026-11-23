"""A fixed calibrated objective throughout sizing and post-sizing quality ranking."""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import time
import numpy as np

from ..v001_lp_geometry.contracts import array_copy
from ..v013_calibrated_quality.objective import CalibratedObjective
from ..v002_fixed_rooms.checks import check_layout
from ..v003_topology_ppo.ecbl import Incompatible
from ..v003_topology_ppo.search import InitialPlacement
from ..v013_calibrated_quality.sizing import evaluate_sizes
from .environment import CalibratedEnvironment
from ..v013_calibrated_quality.models import Regressor
from .models import Forest
from ..v013_calibrated_quality.features import REFERENCE_FEATURES, POST_FEATURES
from ..v010_soft_observation.policy import Policy
from ..v003_topology_ppo.search import SearchConfig
from ..v006_annealed_sizing.sizing import AnnealingConfig
from ..v011_guided_topology.search import (
    GuidedSearchBudget, GuidedSearchResult,
    GuidedSearchConfig as PreviousConfig, GuidedTopologyRefiner as PreviousRefiner,
)


@dataclass(frozen=True)
class GuidedSearchConfig(PreviousConfig):
    min_finalist_seconds: float = .05
    use_prediction: bool = True

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.use_prediction, bool):
            raise ValueError("use_prediction must be boolean")
        if not math.isfinite(self.min_finalist_seconds) or self.min_finalist_seconds < 0:
            raise ValueError("min_finalist_seconds must be finite and nonnegative")


class GuidedTopologyRefiner(PreviousRefiner):
    def __init__(self, policy, reference_model, post_model=None, config=None, *, geometry_config=None, annealing=None):
        super().__init__(policy, GuidedSearchConfig() if config is None else config,
                         geometry_config=geometry_config, annealing=annealing)
        self.reference_model, self.post_model = reference_model, post_model
        if self.config.use_prediction and post_model is None:
            raise ValueError("post-sizing prediction requires its trained model")

    @classmethod
    def from_checkpoints(cls, actor_path, reference_path, post_path=None, config=None):
        policy = Policy.load(actor_path)
        if policy.metadata.get("reward_evaluator") != "v006_annealed_sizing":
            raise ValueError("expected v006 sizing metadata")
        reference = Regressor.load(reference_path, REFERENCE_FEATURES, "reference")
        post = None if post_path is None else Forest.load(post_path, POST_FEATURES, "post_sizing")
        if post is not None:
            if (post.metadata["reference_model_sha256"] != hashlib.sha256(Path(reference_path).read_bytes()).hexdigest()
                    or post.metadata["search_config"] != policy.metadata["search_config"]
                    or post.metadata["annealing"] != policy.metadata["annealing_config"]):
                raise ValueError("post-sizing model belongs to different references or sizing configuration")
        return cls(policy, reference, post, config,
                   geometry_config=SearchConfig(**policy.metadata["search_config"]),
                   annealing=AnnealingConfig(**policy.metadata["annealing_config"]))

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
        objective = CalibratedObjective(problem, self.reference_model)
        cost = objective.measure(layout)[0]
        result = GuidedSearchResult(layout.copy(), cost, cost, objective.objective_id)
        result.diagnostics.update(fast_score="predicted_post_sizing" if self.config.use_prediction else "calibrated_raw", actor_used=self.config.use_policy,
                                  predicted_wire_reference=objective.wire_reference, predicted_area_reference=objective.area_reference,
                                  critic_used=False, quality_model_format=self.post_model.format if self.post_model else None, sizing_passes=[], pool_sizes=[])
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
            env = CalibratedEnvironment(problem, layout, self.geometry_config.extend_factor,
                                        self.reference_model, self.post_model if self.config.use_prediction else None,
                                        initial.topology, objective=objective)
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
            actual_cost = objective.measure(outcome.layout)[0] if valid else math.inf
            improved = valid and actual_cost < result.best_cost - 1e-12
            if improved:
                result.best_cost, result.layout = actual_cost, outcome.layout.copy()
            result.diagnostics["sizing_passes"].append(dict(
                role=role, fast_cost=node.snapshot.cost if node else None,
                raw_calibrated_cost=node.raw_cost if node else None,
                prediction_spread=getattr(node, "prediction_spread", None) if node else None,
                predicted_metrics=getattr(node, "predicted_metrics", np.empty(0)).tolist() if node else None,
                depth=node.depth if node else 0,
                prior=node.prior if node else None, seconds=elapsed, available_seconds=available,
                size_trials=outcome.trials, lp_calls=outcome.lp_calls, feasible=bool(valid), improved=bool(improved),
                optimized_cost=actual_cost if valid else None, failure_reasons=outcome.failure_reasons))
            return elapsed

        reserve = evaluate(env.legacy.initial, "initial")
        result.diagnostics["initial_sized_cost"] = result.best_cost
        if reserve is None or time.perf_counter() >= deadline:
            return finish("max_seconds")
        if result.sizing_evaluations >= budget.max_sizing_evaluations:
            return finish("max_sizing_evaluations")
        env.set_baseline(result.layout)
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
            if remaining < self.config.min_finalist_seconds:
                return finish("insufficient_sizing_time")
            if result.geometry_calls >= budget.max_geometry_calls:
                return finish("max_geometry_calls")
            elapsed = evaluate(env.state(node), "finalist", node)
            if elapsed is None:
                break
            reserve = max(reserve, elapsed)
        return finish("max_seconds" if time.perf_counter() >= deadline else "completed")
