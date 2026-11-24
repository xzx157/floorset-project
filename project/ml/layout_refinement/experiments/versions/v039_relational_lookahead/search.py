"""Raw-protected graph search controlled by relational lookahead Q."""

from dataclasses import dataclass
import math
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v001_lp_geometry.contracts import (
    array_copy,
)
from project.ml.layout_refinement.experiments.versions.v002_fixed_rooms.checks import check_layout
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import Incompatible
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import (
    InitialPlacement,
    SearchConfig,
)
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig,
)
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import Policy
from project.ml.layout_refinement.experiments.versions.v012_budgeted_guided.search import (
    GuidedSearchBudget,
    GuidedSearchResult,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import (
    POST_FEATURES,
    REFERENCE_FEATURES,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.models import (
    Regressor,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import (
    CalibratedObjective,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import (
    GuidedSearchConfig as BaseSearchConfig,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.sizing import (
    evaluate_sizes,
)
from project.ml.layout_refinement.experiments.versions.v014_bounded_quality.models import (
    Forest,
    predicted_components,
)
from project.scripts.experiment_store import sha256

from .environment import RelationalEnvironment
from .features import lookahead_features
from .q_model import LookaheadQ


@dataclass(frozen=True)
class RelationalSearchConfig(BaseSearchConfig):
    use_prediction: bool = False
    q_children: int = 2
    q_frontier_slots: int = 16
    q_parent_every: int = 4
    q_finalists: int = 1
    post_finalists: int = 1
    raw_finalists: int = 4
    q_window: int = 256
    q_risk: float = .50
    global_limit: int = 24
    global_every: int = 3
    random_global: int = 8

    def __post_init__(self):
        super().__post_init__()
        integers = (
            self.q_children,
            self.q_frontier_slots,
            self.q_parent_every,
            self.q_finalists,
            self.post_finalists,
            self.raw_finalists,
            self.q_window,
            self.global_limit,
            self.global_every,
            self.random_global,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0
            for value in integers
        ):
            raise ValueError("Q/search allocation counts must be nonnegative integers")
        if self.q_parent_every < 1 or self.global_every < 1:
            raise ValueError("parent and global proposal periods must be positive")
        if self.q_risk < 0 or not math.isfinite(self.q_risk):
            raise ValueError("q_risk must be finite and nonnegative")
        if self.raw_finalists < 1:
            raise ValueError("at least one raw finalist must be protected")
        if self.raw_finalists + self.q_finalists + self.post_finalists > self.finalists:
            raise ValueError("finalist allocation exceeds the available shortlist")
        if self.q_children > self.children_per_expansion:
            raise ValueError("Q children exceed the per-expansion child count")
        if self.q_frontier_slots > self.frontier_limit:
            raise ValueError("Q frontier slots exceed the frontier limit")
        if self.use_prediction:
            raise ValueError("v039 keeps calibrated raw search control")


class RelationalLookaheadRefiner:
    """Use Q to select future raw-search basins while preserving raw quotas."""

    def __init__(
        self,
        policy,
        reference_model,
        post_model=None,
        q_model=None,
        config=None,
        *,
        geometry_config=None,
        annealing=None,
    ):
        if policy.format != Policy.format:
            raise ValueError("relational lookahead requires an ecbl_ppo/v2 Actor")
        self.policy = policy
        self.reference_model = reference_model
        self.shortlist_model = post_model
        self.q_model = q_model
        self.config = RelationalSearchConfig() if config is None else config
        self.geometry_config = SearchConfig() if geometry_config is None else geometry_config
        self.annealing = AnnealingConfig() if annealing is None else annealing
        if self.config.q_finalists and q_model is None:
            raise ValueError("Q finalist allocation requires a Q model")
        if self.config.post_finalists and post_model is None:
            raise ValueError("post-sizing finalist allocation requires its model")
        self._selection = {}

    @classmethod
    def from_checkpoints(
        cls,
        actor_path,
        reference_path,
        *,
        post_path=None,
        q_path=None,
        config=None,
    ):
        policy = Policy.load(actor_path)
        if policy.metadata.get("reward_evaluator") not in (
            "v006_annealed_sizing",
            "v018_calibrated_graph",
        ):
            raise ValueError("unexpected Actor training target")
        reference = Regressor.load(reference_path, REFERENCE_FEATURES, "reference")
        post = None if post_path is None else Forest.load(
            post_path, POST_FEATURES, "post_sizing"
        )
        q_model = None if q_path is None else LookaheadQ.load(q_path)
        if post is not None:
            if post.metadata["reference_model_sha256"] != sha256(Path(reference_path)):
                raise ValueError("post-sizing model uses a different reference model")
            if post.metadata["search_config"] != policy.metadata["search_config"]:
                raise ValueError("post-sizing model uses a different search configuration")
        if q_model is not None and q_model.metadata.get("source") is None:
            raise ValueError("Q checkpoint is missing training provenance")
        return cls(
            policy,
            reference,
            post,
            q_model,
            config,
            geometry_config=SearchConfig(**policy.metadata["search_config"]),
            annealing=AnnealingConfig(**policy.metadata["annealing_config"]),
        )

    def _children(self, candidates):
        count = min(self.config.children_per_expansion, len(candidates))
        quality = sorted(candidates, key=lambda node: (node.raw_cost, node.depth))
        q_count = min(count, self.config.q_children) if self.q_model is not None else 0
        chosen = quality[: count - q_count]
        if q_count:
            for node in sorted(
                candidates,
                key=lambda node: (-getattr(node, "q_acquisition", -np.inf), node.raw_cost),
            ):
                if len(chosen) >= count:
                    break
                if node not in chosen:
                    chosen.append(node)
        for node in quality:
            if len(chosen) >= count:
                break
            if node not in chosen:
                chosen.append(node)
        return chosen

    def _trim(self, frontier):
        if len(frontier) <= self.config.frontier_limit:
            return frontier
        count = self.config.frontier_limit
        q_count = min(self.config.q_frontier_slots, count) if self.q_model is not None else 0
        nodes = list(frontier.values())
        keep = sorted(nodes, key=lambda node: (node.raw_cost, node.depth))[: count - q_count]
        if q_count:
            for node in sorted(
                nodes,
                key=lambda node: (-getattr(node, "q_acquisition", -np.inf), node.raw_cost),
            ):
                if len(keep) >= count:
                    break
                if node not in keep:
                    keep.append(node)
        return {node.topology: node for node in keep}

    def _shortlist(self, env, limit):
        if limit <= 0:
            return []
        ordered, signatures = [], set()
        for node in sorted(
            (node for node in env.cache.values() if node is not env.root),
            key=lambda node: (node.raw_cost, node.depth),
        ):
            signature = np.round(node.raw, 8).tobytes()
            if signature not in signatures:
                ordered.append(node)
                signatures.add(signature)
        if not ordered:
            return []
        chosen = ordered[: min(limit, self.config.raw_finalists)]
        if self.config.post_finalists and len(chosen) < limit:
            near = ordered[: max(limit * 4, limit)]
            if near:
                residuals = self.shortlist_model.tree_predictions(env.observations(near))
                physical = predicted_components(
                    [node.raw_metrics for node in near], residuals
                )
                costs = env.objective.from_metrics(
                    physical[:, :, 0], physical[:, :, 1], physical[:, :, 2]
                )
                risk = float(self.shortlist_model.metadata.get("risk", 0.))
                blend = float(self.shortlist_model.metadata.get("blend", 1.))
                predicted = (
                    (1 - blend) * np.asarray([node.raw_cost for node in near])
                    + blend * (costs.mean(axis=0) + risk * costs.std(axis=0))
                )
                for index in np.argsort(predicted, kind="stable"):
                    node = near[int(index)]
                    if node not in chosen:
                        chosen.append(node)
                        break
        if self.config.q_finalists and len(chosen) < limit:
            near = ordered[: self.config.q_window]
            for node in sorted(
                near,
                key=lambda node: (-getattr(node, "q_acquisition", -np.inf), node.raw_cost),
            ):
                if node not in chosen:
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
            raise ValueError("use GuidedSearchBudget for the graph search counters")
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
        result.diagnostics.update(
            fast_score="calibrated_raw",
            actor_used=True,
            critic_used=False,
            relational_q_used=self.q_model is not None,
            sizing_passes=[],
            pool_sizes=[],
        )
        env = None

        def finish(reason):
            if env is not None:
                result.topology_trials = env.counts["topology_trials"]
                result.fast_scores = env.counts["fast_scores"]
                result.unique_topologies = len(env.cache)
                result.diagnostics.update(
                    cache_hits=env.counts["duplicates"],
                    invalid_topologies=env.counts["invalid"],
                    proposal_sources=dict(env.sources),
                    global_swap=env.counts["global_swap"],
                    global_relocate=env.counts["global_relocate"],
                    max_depth=max(node.depth for node in env.cache.values()),
                )
            result.stop_reason = reason
            if reason.startswith(("max_", "insufficient_")):
                result.status = "budget_exhausted"
            elif not result.sizing_evaluations:
                result.status = "initial_only"
            result.elapsed_seconds = time.perf_counter() - started
            result.diagnostics["shortlist_selection"] = dict(self._selection)
            return result

        if min(
            budget.max_seconds,
            budget.geometry_max_seconds,
            budget.max_geometry_calls,
            budget.max_sizing_evaluations,
        ) == 0:
            return finish("zero_budget")
        if problem.block_count == 0 or problem.constraints[:, 1].all():
            return finish("no_legal_candidate")
        try:
            env = RelationalEnvironment(
                problem,
                layout,
                self.geometry_config.extend_factor,
                self.reference_model,
                None,
                initial.topology,
                objective=objective,
                global_limit=self.config.global_limit,
                global_every=self.config.global_every,
                random_global=self.config.random_global,
                feature_period=self.geometry_config.steps_per_episode,
            )
        except (Incompatible, ValueError) as exc:
            result.diagnostics["initial_error"] = str(exc)
            return finish("unrepresentable_initial")

        def evaluate(state, role, node=None):
            began = time.perf_counter()
            available = deadline - began
            calls = budget.max_geometry_calls - result.geometry_calls
            if (
                available <= 0
                or calls <= 0
                or result.sizing_evaluations >= budget.max_sizing_evaluations
            ):
                return None
            outcome = evaluate_sizes(
                env,
                state,
                self.geometry_config,
                self.annealing,
                calls,
                deadline,
                budget.geometry_max_seconds,
                budget.seed
                + result.sizing_evaluations * self.geometry_config.steps_per_episode,
            )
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
            result.diagnostics["sizing_passes"].append(
                dict(
                    role=role,
                    fast_cost=node.snapshot.cost if node else None,
                    raw_calibrated_cost=node.raw_cost if node else None,
                    q_score=getattr(node, "q_score", None) if node else None,
                    q_spread=getattr(node, "q_spread", None) if node else None,
                    depth=node.depth if node else 0,
                    seconds=elapsed,
                    available_seconds=available,
                    size_trials=outcome.trials,
                    lp_calls=outcome.lp_calls,
                    feasible=bool(valid),
                    improved=bool(improved),
                    optimized_cost=actual_cost if valid else None,
                    failure_reasons=outcome.failure_reasons,
                )
            )
            return elapsed

        reserve = evaluate(env.legacy.initial, "initial")
        result.diagnostics["initial_sized_cost"] = result.best_cost
        if reserve is None or time.perf_counter() >= deadline:
            return finish("max_seconds")
        if result.sizing_evaluations >= budget.max_sizing_evaluations:
            return finish("max_sizing_evaluations")
        env.set_baseline(result.layout)
        screening_started = time.perf_counter()
        screen_deadline = screening_started + self.config.search_fraction * max(
            0., deadline - screening_started
        )
        frontier = {env.root.topology: env.root}
        rng = np.random.default_rng(budget.seed)
        best_raw = float(env.root.raw_cost)
        screening_stop = "frontier_empty"
        while frontier:
            if time.perf_counter() >= screen_deadline:
                screening_stop = "screening_time"
                break
            limits = (
                (result.expansions >= budget.max_expansions, "max_expansions"),
                (
                    env.counts["topology_trials"] >= budget.max_topology_trials,
                    "max_topology_trials",
                ),
                (env.counts["fast_scores"] >= budget.max_fast_scores, "max_fast_scores"),
            )
            hit = next((name for reached, name in limits if reached), None)
            if hit:
                screening_stop = hit
                break
            q_parent = (
                self.q_model is not None
                and result.expansions % self.config.q_parent_every
                == self.config.q_parent_every - 1
            )
            if q_parent:
                parent = max(
                    frontier.values(),
                    key=lambda node: (
                        getattr(node, "q_acquisition", -np.inf),
                        -node.raw_cost,
                    ),
                )
            else:
                parent = min(frontier.values(), key=lambda node: (node.raw_cost, node.depth))
            frontier.pop(parent.topology)
            if parent.depth >= self.config.max_depth:
                continue
            candidates, _actions = env.candidates(
                parent,
                self.config.candidate_pool,
                self.config.guided_swaps,
                budget.max_topology_trials,
                budget.max_fast_scores,
                rng,
                lambda: time.perf_counter() >= screen_deadline,
            )
            result.expansions += 1
            result.diagnostics["pool_sizes"].append(len(candidates))
            if not candidates:
                continue
            if self.q_model is not None:
                features = lookahead_features(
                    parent,
                    candidates,
                    self.policy,
                    initial_raw=float(env.root.raw_cost),
                    best_raw_so_far=best_raw,
                    step=result.expansions - 1,
                    steps=max(1, budget.max_expansions),
                    max_depth=self.config.max_depth,
                )
                mean, spread = self.q_model.score(features)
                for node, score, deviation in zip(candidates, mean, spread):
                    node.q_score = float(score)
                    node.q_spread = float(deviation)
                    node.q_acquisition = float(score - self.config.q_risk * deviation)
            best_raw = min(best_raw, *(float(node.raw_cost) for node in candidates))
            frontier.update(
                (node.topology, node) for node in self._children(candidates)
            )
            frontier = self._trim(frontier)
        result.diagnostics.update(
            screening_stop_reason=screening_stop,
            screening_seconds=time.perf_counter() - screening_started,
            best_raw=best_raw,
        )
        shortlist = self._shortlist(
            env,
            min(
                self.config.finalists,
                max(0, budget.max_sizing_evaluations - result.sizing_evaluations),
            ),
        )
        result.diagnostics["shortlist_size"] = len(shortlist)
        self._selection = dict(
            raw=sum(node in shortlist for node in sorted(env.cache.values(), key=lambda n: n.raw_cost)[: self.config.raw_finalists]),
            q=sum(
                node in shortlist
                for node in sorted(
                    env.cache.values(),
                    key=lambda node: -getattr(node, "q_acquisition", -np.inf),
                )[:1]
            ),
            finalists=[
                dict(
                    raw_cost=float(node.raw_cost),
                    q_score=getattr(node, "q_score", None),
                    q_spread=getattr(node, "q_spread", None),
                    depth=int(node.depth),
                    origin=getattr(node, "origin", "unknown"),
                )
                for node in shortlist
            ],
        )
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
        return finish(
            "max_seconds" if time.perf_counter() >= deadline else "completed"
        )
