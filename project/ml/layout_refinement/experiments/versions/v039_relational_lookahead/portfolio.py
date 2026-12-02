"""Portfolio search that preserves the stock raw beam and adds Q exploration."""

from dataclasses import dataclass
import math
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v001_lp_geometry.contracts import (
    array_copy,
)
from project.ml.layout_refinement.experiments.versions.v002_fixed_rooms.checks import (
    check_layout,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import (
    Incompatible,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import (
    InitialPlacement,
)
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig,
)
from project.ml.layout_refinement.experiments.versions.v012_budgeted_guided.search import (
    GuidedSearchBudget,
    GuidedSearchResult,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import (
    CalibratedObjective,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.sizing import (
    evaluate_sizes,
)
from project.ml.layout_refinement.experiments.versions.v014_bounded_quality.models import (
    predicted_components,
)

from .environment import RelationalEnvironment
from .features import lookahead_features


@dataclass(frozen=True)
class PortfolioConfig:
    stock_fast_scores: int = 256
    global_fast_scores: int = 256
    stock_expansions: int = 128
    global_expansions: int = 128
    candidate_pool: int = 64
    children: int = 8
    frontier_limit: int = 128
    stock_raw_slots: int = 4
    global_raw_slots: int = 1
    q_slots: int = 1
    post_slots: int = 1
    q_window: int = 256
    q_risk: float = .50
    guided_swaps: int = 32
    global_limit: int = 24
    global_every: int = 3
    random_global: int = 8
    feature_period: int = 8
    q_parent_every: int = 4

    def __post_init__(self):
        integer_names = (
            "stock_fast_scores",
            "global_fast_scores",
            "stock_expansions",
            "global_expansions",
            "candidate_pool",
            "children",
            "frontier_limit",
            "stock_raw_slots",
            "global_raw_slots",
            "q_slots",
            "post_slots",
            "q_window",
            "guided_swaps",
            "global_limit",
            "global_every",
            "random_global",
            "feature_period",
            "q_parent_every",
        )
        for name in integer_names:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if (
            self.candidate_pool < 1
            or self.children < 1
            or self.frontier_limit < 1
            or self.global_every < 1
            or self.feature_period < 1
            or self.q_parent_every < 1
            or self.stock_raw_slots < 1
        ):
            raise ValueError("portfolio sizes and periods must be positive")
        if self.q_risk < 0 or not math.isfinite(self.q_risk):
            raise ValueError("q_risk must be finite and nonnegative")


def _unique_nodes(env):
    ordered, signatures = [], set()
    for node in sorted(
        (node for node in env.cache.values() if node is not env.root),
        key=lambda node: (node.raw_cost, node.depth),
    ):
        signature = np.round(node.raw, 8).tobytes()
        if signature not in signatures:
            ordered.append(node)
            signatures.add(signature)
    return ordered


def _stock_search(
    problem,
    initial,
    reference_model,
    policy,
    q_model,
    config,
    fast_limit,
    seed,
):
    env = RelationalEnvironment(
        problem,
        initial.layout,
        2.0,
        reference_model,
        None,
        initial.topology,
        objective=CalibratedObjective(problem, reference_model),
        global_limit=0,
        global_every=10**9,
        random_global=0,
        feature_period=config.feature_period,
    )
    frontier = {env.root.topology: env.root}
    proposals = np.random.default_rng(seed + 13)
    expansions = 0
    while (
        frontier
        and env.counts["fast_scores"] < fast_limit
        and expansions < config.stock_expansions
    ):
        parent = min(frontier.values(), key=lambda node: (node.raw_cost, node.depth))
        frontier.pop(parent.topology)
        nodes, _ = env.candidates(
            parent,
            config.candidate_pool,
            config.guided_swaps,
            16384,
            fast_limit,
            proposals,
            lambda: False,
        )
        expansions += 1
        if nodes and q_model is not None:
            features = lookahead_features(
                parent,
                nodes,
                policy,
                initial_raw=float(env.root.raw_cost),
                best_raw_so_far=min(
                    float(env.root.raw_cost),
                    *(float(node.raw_cost) for node in env.cache.values()),
                ),
                step=expansions - 1,
                steps=config.stock_expansions,
                max_depth=128,
            )
            mean, spread = q_model.score(features)
            for node, score, deviation in zip(nodes, mean, spread):
                node.q_score = float(score)
                node.q_spread = float(deviation)
                node.q_acquisition = float(score - config.q_risk * deviation)
        for node in sorted(nodes, key=lambda node: (node.raw_cost, node.depth))[: config.children]:
            frontier[node.topology] = node
        if len(frontier) > config.frontier_limit:
            keep = sorted(frontier.values(), key=lambda node: node.raw_cost)[
                : config.frontier_limit
            ]
            frontier = {node.topology: node for node in keep}
    return env, dict(
        fast_scores=int(env.counts["fast_scores"]),
        expansions=int(expansions),
        unique_topologies=int(len(env.cache)),
    )


def _global_search(
    problem,
    initial,
    reference_model,
    policy,
    q_model,
    config,
    fast_limit,
    seed,
):
    env = RelationalEnvironment(
        problem,
        initial.layout,
        2.0,
        reference_model,
        None,
        initial.topology,
        objective=CalibratedObjective(problem, reference_model),
        global_limit=config.global_limit,
        global_every=config.global_every,
        random_global=config.random_global,
        feature_period=config.feature_period,
    )
    frontier = {env.root.topology: env.root}
    proposals = np.random.default_rng(seed + 7919)
    expansions = 0
    best_raw = float(env.root.raw_cost)
    while (
        frontier
        and env.counts["fast_scores"] < fast_limit
        and expansions < config.global_expansions
    ):
        if q_model is not None and expansions % config.q_parent_every == config.q_parent_every - 1:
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
        candidates, _ = env.candidates(
            parent,
            config.candidate_pool,
            config.guided_swaps,
            16384,
            fast_limit,
            proposals,
            lambda: False,
        )
        expansions += 1
        if not candidates:
            continue
        if q_model is not None:
            features = lookahead_features(
                parent,
                candidates,
                policy,
                initial_raw=float(env.root.raw_cost),
                best_raw_so_far=best_raw,
                step=expansions - 1,
                steps=config.global_expansions,
                max_depth=128,
            )
            mean, spread = q_model.score(features)
            for node, score, deviation in zip(candidates, mean, spread):
                node.q_score = float(score)
                node.q_spread = float(deviation)
                node.q_acquisition = float(score - config.q_risk * deviation)
        best_raw = min(best_raw, *(float(node.raw_cost) for node in candidates))
        quality = sorted(candidates, key=lambda node: (node.raw_cost, node.depth))
        chosen = quality[: config.children]
        if q_model is not None:
            chosen = quality[: max(0, config.children - 2)]
            for node in sorted(
                candidates,
                key=lambda node: (-getattr(node, "q_acquisition", -np.inf), node.raw_cost),
            ):
                if len(chosen) >= config.children:
                    break
                if node not in chosen:
                    chosen.append(node)
        for node in chosen:
            frontier[node.topology] = node
        if len(frontier) > config.frontier_limit:
            if q_model is None:
                keep = sorted(frontier.values(), key=lambda node: node.raw_cost)[
                    : config.frontier_limit
                ]
            else:
                q_slots = min(config.frontier_limit // 8, len(frontier))
                keep = sorted(frontier.values(), key=lambda node: node.raw_cost)[
                    : config.frontier_limit - q_slots
                ]
                for node in sorted(
                    frontier.values(),
                    key=lambda node: (-getattr(node, "q_acquisition", -np.inf), node.raw_cost),
                ):
                    if len(keep) >= config.frontier_limit:
                        break
                    if node not in keep:
                        keep.append(node)
            frontier = {node.topology: node for node in keep}
    return env, dict(
        fast_scores=int(env.counts["fast_scores"]),
        expansions=int(expansions),
        unique_topologies=int(len(env.cache)),
        global_swap=int(env.counts["global_swap"]),
        global_relocate=int(env.counts["global_relocate"]),
    )


class PortfolioRefiner:
    """Merge stock and relational candidates before one shared sizing stage."""

    def __init__(
        self,
        policy,
        reference_model,
        post_model,
        q_model,
        config=None,
        *,
        geometry_config,
        annealing,
    ):
        self.policy = policy
        self.reference_model = reference_model
        self.post_model = post_model
        self.q_model = q_model
        self.config = PortfolioConfig() if config is None else config
        self.geometry_config = geometry_config
        self.annealing = annealing
        if self.config.post_slots and post_model is None:
            raise ValueError("post slots require a post-sizing model")
        if self.config.q_slots and q_model is None:
            raise ValueError("Q slots require a Q model")

    def refine(self, problem, initial, budget=None):
        budget = GuidedSearchBudget() if budget is None else budget
        if not isinstance(budget, GuidedSearchBudget):
            raise ValueError("use GuidedSearchBudget")
        started = time.perf_counter()
        deadline = started + budget.max_seconds
        if isinstance(initial, dict):
            initial = InitialPlacement(**initial)
        if not isinstance(initial, InitialPlacement) or initial.schema_version != 1:
            raise ValueError("expected InitialPlacement v1")
        layout = array_copy(initial.layout)
        if not check_layout(problem, layout).is_feasible:
            raise ValueError("stage-one layout must be hard-legal")
        stock_limit = min(self.config.stock_fast_scores, budget.max_fast_scores)
        remaining_fast = max(0, budget.max_fast_scores - stock_limit)
        global_limit = min(self.config.global_fast_scores, remaining_fast)
        stock_env, stock_graph = _stock_search(
            problem,
            initial,
            self.reference_model,
            self.policy,
            self.q_model,
            self.config,
            stock_limit,
            budget.seed,
        )
        global_env, global_graph = _global_search(
            problem,
            initial,
            self.reference_model,
            self.policy,
            self.q_model,
            self.config,
            global_limit,
            budget.seed + 104729,
        )
        objective = stock_env.objective
        result = GuidedSearchResult(
            layout.copy(),
            float(objective.measure(layout)[0]),
            float(objective.measure(layout)[0]),
            objective.objective_id,
        )
        result.fast_scores = stock_graph["fast_scores"] + global_graph["fast_scores"]
        result.unique_topologies = len(stock_env.cache) + len(global_env.cache) - 1
        result.expansions = stock_graph["expansions"] + global_graph["expansions"]
        result.diagnostics.update(
            portfolio=dict(stock=stock_graph, global_=global_graph),
            fast_score="calibrated_raw",
            shortlist_selection={},
            sizing_passes=[],
        )

        def evaluate(node, role):
            remaining = deadline - time.perf_counter()
            calls = budget.max_geometry_calls - result.geometry_calls
            if (
                remaining <= 0
                or calls <= 0
                or result.sizing_evaluations >= budget.max_sizing_evaluations
            ):
                return False
            outcome = evaluate_sizes(
                stock_env,
                stock_env.state(node),
                self.geometry_config,
                self.annealing,
                calls,
                deadline,
                budget.geometry_max_seconds,
                budget.seed
                + result.sizing_evaluations * self.geometry_config.steps_per_episode,
            )
            result.sizing_evaluations += 1
            result.geometry_calls += outcome.calls
            result.lp_calls += outcome.lp_calls
            result.size_trials += outcome.trials
            valid = outcome.layout is not None and check_layout(problem, outcome.layout).is_feasible
            cost = objective.measure(outcome.layout)[0] if valid else math.inf
            improved = valid and cost < result.best_cost - 1e-12
            if improved:
                result.best_cost = float(cost)
                result.layout = outcome.layout.copy()
            result.diagnostics["sizing_passes"].append(
                dict(
                    role=role,
                    source=getattr(node, "portfolio_source", "unknown"),
                    raw_cost=float(node.raw_cost),
                    q_score=getattr(node, "q_score", None),
                    q_spread=getattr(node, "q_spread", None),
                    feasible=bool(valid),
                    improved=bool(improved),
                    cost=float(cost) if valid else None,
                    lp_calls=int(outcome.lp_calls),
                    size_trials=int(outcome.trials),
                    seconds=float(time.perf_counter() - (deadline - remaining)),
                )
            )
            return True

        initial_sized = evaluate(stock_env.root, "initial")
        if not initial_sized:
            result.status = "budget_exhausted"
            result.stop_reason = "max_seconds"
            result.elapsed_seconds = time.perf_counter() - started
            return result
        if result.sizing_evaluations >= budget.max_sizing_evaluations:
            result.stop_reason = "max_sizing_evaluations"
            result.elapsed_seconds = time.perf_counter() - started
            return result
        stock_env.set_baseline(result.layout)

        stock_nodes = _unique_nodes(stock_env)
        global_nodes = _unique_nodes(global_env)
        for node in stock_nodes:
            node.portfolio_source = "stock"
        for node in global_nodes:
            node.portfolio_source = "global"
        chosen, signatures = [], set()

        def add(node):
            signature = np.round(node.raw, 8).tobytes()
            if signature in signatures or node is stock_env.root:
                return
            signatures.add(signature)
            chosen.append(node)

        for node in stock_nodes[: self.config.stock_raw_slots]:
            add(node)
        for node in global_nodes[: self.config.global_raw_slots]:
            add(node)
        if self.config.q_slots:
            q_pool = sorted(
                stock_nodes[: self.config.q_window]
                + [
                    node
                    for node in global_nodes[: self.config.q_window]
                    if node not in stock_nodes
                ],
                key=lambda node: (node.raw_cost, node.depth),
            )
            for node in sorted(
                q_pool,
                key=lambda node: (-getattr(node, "q_acquisition", -np.inf), node.raw_cost),
            ):
                if len(chosen) >= self.config.stock_raw_slots + self.config.global_raw_slots + self.config.q_slots:
                    break
                add(node)
        union = sorted(
            stock_nodes + [node for node in global_nodes if node not in stock_nodes],
            key=lambda node: (node.raw_cost, node.depth),
        )
        if self.config.post_slots and union:
            near = union[: max(8, self.config.q_window)]
            residuals = self.post_model.tree_predictions(stock_env.observations(near))
            physical = predicted_components(
                [node.raw_metrics for node in near],
                residuals,
            )
            costs = stock_env.objective.from_metrics(
                physical[:, :, 0],
                physical[:, :, 1],
                physical[:, :, 2],
            )
            risk = float(self.post_model.metadata.get("risk", 0.))
            blend = float(self.post_model.metadata.get("blend", 1.))
            predicted = (
                (1 - blend) * np.asarray([node.raw_cost for node in near])
                + blend * (costs.mean(axis=0) + risk * costs.std(axis=0))
            )
            for index in np.argsort(predicted, kind="stable"):
                if len(chosen) >= (
                    self.config.stock_raw_slots
                    + self.config.global_raw_slots
                    + self.config.q_slots
                    + self.config.post_slots
                ):
                    break
                add(near[int(index)])
        for node in union:
            if len(chosen) >= budget.max_sizing_evaluations - 1:
                break
            add(node)
        result.diagnostics["shortlist_selection"] = dict(
            finalists=[
                dict(
                    source=getattr(node, "portfolio_source", "unknown"),
                    raw_cost=float(node.raw_cost),
                    q_score=getattr(node, "q_score", None),
                    q_spread=getattr(node, "q_spread", None),
                    depth=int(node.depth),
                )
                for node in chosen
            ]
        )
        for node in chosen:
            if not evaluate(node, "finalist"):
                break
        result.stop_reason = (
            "max_seconds" if time.perf_counter() >= deadline else "completed"
        )
        if result.stop_reason.startswith("max_"):
            result.status = "budget_exhausted"
        result.elapsed_seconds = time.perf_counter() - started
        return result
