"""GA local refinement with sizing-aware HyperGCN accept/reject control."""

from dataclasses import dataclass
import math
from types import SimpleNamespace
import time

import numpy as np
import torch

from project.ml.layout_refinement.experiments.versions.v001_lp_geometry.contracts import (
    array_copy,
)
from project.ml.layout_refinement.experiments.versions.v002_fixed_rooms.checks import (
    check_layout,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import (
    InitialPlacement,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import ECBL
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
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.environment import (
    RelationalEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.features import (
    FEATURE_NAMES,
    lookahead_features,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.operators import (
    action_blocks,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.portfolio import (
    _stock_search as stock_beam_search,
)

from .genome import (
    Individual,
    decode_raw,
    evaluate_topology,
    mutate_topology,
    semantic_crossover_topologies,
)
from .hypergraph import HyperGraph


ACTION_FEATURES = len(FEATURE_NAMES)


@dataclass(frozen=True)
class GARLConfig:
    population_size: int = 16
    elite_count: int = 5
    generations: int = 12
    tournament_size: int = 3
    crossover_probability: float = .55
    mutation_steps: int = 2
    max_raw_evaluations: int = 256
    seed_fast_scores: int = 128
    candidate_pool: int = 12
    guided_swaps: int = 12
    rl_children: int = 1
    rl_steps: int = 3
    rl_raw_window: int = 5
    rl_every: int = 1
    accept_steps: int = 6
    proposal_pool: int = 8
    accept_threshold: float = .5
    rl_population: bool = True
    aging_base: int = 4
    finalists: int = 6
    global_limit: int = 12
    global_every: int = 3
    random_global: int = 4

    def __post_init__(self):
        integers = (
            self.population_size,
            self.elite_count,
            self.generations,
            self.tournament_size,
            self.mutation_steps,
            self.max_raw_evaluations,
            self.seed_fast_scores,
            self.candidate_pool,
            self.guided_swaps,
            self.rl_children,
            self.rl_steps,
            self.rl_raw_window,
            self.rl_every,
            self.accept_steps,
            self.proposal_pool,
            self.aging_base,
            self.finalists,
            self.global_limit,
            self.global_every,
            self.random_global,
        )
        for value in integers:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError("GA/RL counts must be nonnegative integers")
        if (
            self.population_size < 2
            or self.elite_count < 1
            or self.elite_count >= self.population_size
            or self.generations < 1
            or self.tournament_size < 1
            or self.mutation_steps < 1
            or self.max_raw_evaluations < 1
            or self.seed_fast_scores < 1
            or self.candidate_pool < 1
            or self.rl_steps < 1
            or self.rl_raw_window < 1
            or self.rl_every < 1
            or self.accept_steps < 1
            or self.proposal_pool < 1
            or self.aging_base < 1
            or self.finalists < 1
            or self.global_every < 1
        ):
            raise ValueError("invalid GA/RL positive counts")
        if not 0 <= self.crossover_probability <= 1:
            raise ValueError("crossover probability must be in [0, 1]")
        if not 0 <= self.accept_threshold <= 1:
            raise ValueError("accept threshold must be in [0, 1]")
        if not isinstance(self.rl_population, bool):
            raise ValueError("rl_population must be boolean")


class _ZeroPrior:
    def _network(self, name, features):
        if name != "actor":
            raise ValueError("zero prior only exposes actor")
        return None, np.zeros(len(features), dtype=np.float64)


def _state_context(parent_raw, root_raw, best_raw, step, steps, menu_size, pool_size):
    return np.asarray(
        (
            np.log(max(parent_raw, 1e-12) / max(root_raw, 1e-12)),
            np.log(max(best_raw, 1e-12) / max(root_raw, 1e-12)),
            float(step) / max(1, steps),
            min(menu_size, pool_size) / max(1, pool_size),
            np.log(max(best_raw, 1e-12) / max(parent_raw, 1e-12)),
        ),
        dtype=np.float32,
    )


def _menu_features(parent, candidates, initial_raw, best_raw, step, steps, max_depth=128):
    return lookahead_features(
        parent,
        candidates,
        _ZeroPrior(),
        initial_raw=initial_raw,
        best_raw_so_far=best_raw,
        step=step,
        steps=steps,
        max_depth=max_depth,
    )


class HypergraphGARefiner:
    """GA explores the CBL population; the hypergraph policy refines children."""

    def __init__(
        self,
        policy,
        reference_model,
        config=None,
        *,
        geometry_config,
        annealing,
        use_rl=True,
        rng_seed=0,
    ):
        self.policy = policy
        self.reference_model = reference_model
        self.config = GARLConfig() if config is None else config
        self.geometry_config = geometry_config
        self.annealing = annealing
        self.use_rl = bool(use_rl)
        self.rng_seed = int(rng_seed)
        self._extra_sizing_evaluations = 0
        self._extra_geometry_calls = 0
        self._extra_lp_calls = 0
        self._sizing_probe_cache = {}

    def _tournament(self, population, rng):
        count = min(self.config.tournament_size, len(population))
        indices = rng.choice(len(population), size=count, replace=False)
        return population[int(min(indices, key=lambda index: population[int(index)].raw_cost))]

    def _select_finalists(
        self,
        archive,
        initial,
        problem,
        sizes,
        reference_xy,
        objective,
    ):
        """Return archive finalists; subclasses may rank with a learned selector."""
        return [
            item for item in sorted(archive.values(), key=lambda item: item.raw_cost)
            if item.topology != initial.topology
        ][: self.config.finalists]

    def _ga_offspring(
        self,
        population,
        problem,
        objective,
        sizes,
        reference_xy,
        initial,
        rng,
        graph,
    ):
        """Create one GA offspring; raw candidate accounting is returned."""
        first = self._tournament(population, rng)
        if rng.random() < self.config.crossover_probability:
            second = self._tournament(population, rng)
            if second is not first:
                crossed = semantic_crossover_topologies(
                    problem,
                    objective,
                    first.topology,
                    second.topology,
                    sizes,
                    reference_xy,
                    rng,
                )
                if crossed is not None:
                    topology, cost = crossed
                    return Individual(
                        topology,
                        cost,
                        lineage="crossover",
                        evaluated=1,
                    ), 1
        mutated = mutate_topology(
            problem,
            objective,
            first.topology,
            sizes,
            reference_xy,
            rng,
            steps=self.config.mutation_steps,
            greedy_probability=.35,
        )
        if mutated is None:
            return None, 0
        topology, cost = mutated
        return Individual(
            topology,
            cost,
            lineage="mutation",
            evaluated=1,
        ), 1

    def _rl_refine(
        self,
        problem,
        initial,
        objective,
        individual,
        graph,
        budget,
        rng,
        archive,
        *,
        sample,
    ):
        environment = RelationalEnvironment(
            problem,
            initial.layout,
            2.0,
            self.reference_model,
            None,
            individual.topology,
            objective=objective,
            global_limit=self.config.global_limit,
            global_every=self.config.global_every,
            random_global=self.config.random_global,
            feature_period=8,
        )
        current = environment.root
        best = individual
        root_raw = float(environment.root.raw_cost)
        best_raw = float(best.raw_cost)
        used = 0
        for step in range(self.config.accept_steps):
            candidates, actions = environment.candidates(
                current,
                self.config.candidate_pool,
                self.config.guided_swaps,
                16384,
                4096,
                rng,
                lambda: False,
            )
            used += len(candidates)
            if not candidates:
                break
            features = _menu_features(
                current,
                candidates,
                root_raw,
                best_raw,
                step,
                self.config.accept_steps,
            )
            order = np.argsort(
                [node.raw_cost for node in candidates],
                kind="stable",
            )[: min(self.config.proposal_pool, len(candidates))]
            candidates = [candidates[int(index)] for index in order]
            actions = [actions[int(index)] for index in order]
            features = features[order]
            blocks = [action_blocks(current.topology, action) for action in actions]
            context = _state_context(
                current.raw_cost,
                root_raw,
                best_raw,
                step,
                self.config.accept_steps,
                len(candidates),
                self.config.candidate_pool,
            )
            with torch.no_grad():
                probabilities = [
                    self.policy.accept_probability(
                        graph,
                        current.raw,
                        candidate.raw,
                        features[index],
                        blocks[index][0],
                        blocks[index][1],
                        context,
                    )
                    for index, candidate in enumerate(candidates)
                ]
            chosen = int(np.argmax(probabilities))
            if probabilities[chosen] < self.config.accept_threshold:
                break
            current = candidates[chosen]
            candidate = Individual(
                current.topology,
                float(current.raw_cost),
                age=0,
                lineage=f"accept:{step}",
                evaluated=len(candidates),
            )
            archive[candidate.topology] = candidate
            if candidate.raw_cost < best.raw_cost - 1e-12:
                best = candidate
            best_raw = min(best_raw, candidate.raw_cost)
        return best, used

    def refine(self, problem, initial, budget):
        if not isinstance(budget, GuidedSearchBudget):
            raise ValueError("use GuidedSearchBudget")
        if isinstance(initial, dict):
            initial = InitialPlacement(**initial)
        if not isinstance(initial, InitialPlacement) or initial.schema_version != 1:
            raise ValueError("expected InitialPlacement v1")
        if not check_layout(problem, initial.layout).is_feasible:
            raise ValueError("stage-one layout must be hard-legal")
        self._extra_sizing_evaluations = 0
        self._extra_geometry_calls = 0
        self._extra_lp_calls = 0
        self._sizing_probe_cache = {}
        started = time.perf_counter()
        objective = CalibratedObjective(problem, self.reference_model)
        root_layout = array_copy(initial.layout)
        root_raw = float(objective.measure(root_layout)[0])
        sizes = root_layout[:, 2:].copy()
        reference_xy = root_layout[:, :2].copy()
        ga_rng = np.random.default_rng(self.rng_seed + int(budget.seed))
        rl_rng = np.random.default_rng(self.rng_seed + int(budget.seed) + 7919)
        graph = HyperGraph.from_problem(problem)
        root_topology = (
            initial.topology
            if initial.topology is not None
            else ECBL.from_layout(root_layout, extend_factor=2.0)
        )
        root = Individual(root_topology, root_raw, lineage="initial", evaluated=1)
        seed_limit = min(self.config.seed_fast_scores, self.config.max_raw_evaluations)
        seed_environment, seed_graph = stock_beam_search(
            problem,
            initial,
            self.reference_model,
            None,
            None,
            SimpleNamespace(
                candidate_pool=64,
                guided_swaps=32,
                stock_expansions=128,
                children=8,
                frontier_limit=128,
                feature_period=8,
            ),
            seed_limit,
            int(budget.seed),
        )
        archive = {root.topology: root}
        population = [root]
        for node in sorted(seed_environment.cache.values(), key=lambda item: item.raw_cost):
            if node.topology == root.topology:
                continue
            individual = Individual(
                node.topology,
                float(node.raw_cost),
                lineage="beam_seed",
            )
            archive[individual.topology] = individual
            if len(population) < self.config.population_size:
                population.append(individual)
        raw_evaluations = 1 + int(seed_environment.counts["fast_scores"])
        ga_evaluations = raw_evaluations
        while (
            len(population) < self.config.population_size
            and ga_evaluations < self.config.max_raw_evaluations
            and time.perf_counter() < started + budget.max_seconds
        ):
            mutated = mutate_topology(
                problem,
                objective,
                root.topology,
                sizes,
                reference_xy,
                ga_rng,
                steps=1 + int(ga_rng.integers(3)),
                greedy_probability=.10,
            )
            if mutated is None:
                continue
            topology, cost = mutated
            individual = Individual(topology, cost, lineage="initial_mutation", evaluated=1)
            archive[topology] = individual
            population.append(individual)
            raw_evaluations += 1
            ga_evaluations += 1
        generation = 0
        while (
            generation < self.config.generations
            and ga_evaluations < self.config.max_raw_evaluations
            and time.perf_counter() < started + budget.max_seconds
        ):
            population.sort(key=lambda item: item.raw_cost)
            offspring = []
            needed = self.config.population_size - self.config.elite_count
            for _ in range(needed):
                if ga_evaluations >= self.config.max_raw_evaluations:
                    break
                child, used = self._ga_offspring(
                    population,
                    problem,
                    objective,
                    sizes,
                    reference_xy,
                    initial,
                    ga_rng,
                    graph,
                )
                if child is None:
                    continue
                archive[child.topology] = child
                raw_evaluations += used
                ga_evaluations += used
                offspring.append(child)
            if self.use_rl and offspring and generation % self.config.rl_every == 0:
                for child in sorted(offspring, key=lambda item: item.raw_cost)[: self.config.rl_children]:
                    if raw_evaluations >= self.config.max_raw_evaluations:
                        break
                    refined, used = self._rl_refine(
                        problem,
                        initial,
                        objective,
                        child,
                        graph,
                        budget,
                        rl_rng,
                        archive,
                        sample=False,
                    )
                    raw_evaluations += used
                    if self.config.rl_population and refined.raw_cost < child.raw_cost:
                        offspring.append(refined)
            candidates = population[: self.config.elite_count] + offspring
            ranked = sorted(candidates, key=lambda item: item.raw_cost)
            survivors = []
            for rank, individual in enumerate(ranked):
                individual.age += 1
                limit = self.config.aging_base + max(0, self.config.elite_count - rank)
                if len(survivors) < self.config.population_size and individual.age <= limit:
                    survivors.append(individual)
            if len(survivors) < self.config.population_size:
                for individual in sorted(archive.values(), key=lambda item: item.raw_cost):
                    if individual in survivors:
                        continue
                    survivors.append(individual.clone(age=0))
                    if len(survivors) >= self.config.population_size:
                        break
            population = survivors[: self.config.population_size]
            generation += 1
        population.sort(key=lambda item: item.raw_cost)

        final_environment = RelationalEnvironment(
            problem,
            root_layout,
            2.0,
            self.reference_model,
            None,
            initial.topology,
            objective=objective,
        )
        result = GuidedSearchResult(
            root_layout.copy(),
            root_raw,
            root_raw,
            objective.objective_id,
        )
        result.fast_scores = raw_evaluations
        result.sizing_evaluations = self._extra_sizing_evaluations
        result.geometry_calls = self._extra_geometry_calls
        result.lp_calls = self._extra_lp_calls
        result.diagnostics["ga_evaluations"] = ga_evaluations
        result.expansions = generation
        result.unique_topologies = len(archive)
        result.diagnostics.update(
            phase="hypergraph_ga_rl",
            use_rl=self.use_rl,
            generations=generation,
            population=[float(item.raw_cost) for item in population],
            archive_size=len(archive),
            policy_metadata=dict(self.policy.metadata),
        )
        finalist_individuals = self._select_finalists(
            archive,
            initial,
            problem,
            sizes,
            reference_xy,
            objective,
        )
        result.diagnostics["finalist_raw"] = [float(item.raw_cost) for item in finalist_individuals]
        deadline = started + budget.max_seconds

        def evaluate(node):
            cached = self._sizing_probe_cache.get(repr(node.topology))
            if cached is not None:
                if (
                    cached["valid"]
                    and cached["layout"] is not None
                    and cached["cost"] < result.best_cost - 1e-12
                ):
                    result.best_cost = float(cached["cost"])
                    result.layout = cached["layout"].copy()
                return True
            remaining = deadline - time.perf_counter()
            calls = budget.max_geometry_calls - result.geometry_calls
            if remaining <= 0 or calls <= 0:
                return False
            outcome = evaluate_sizes(
                final_environment,
                final_environment.state(node),
                self.geometry_config,
                self.annealing,
                calls,
                deadline,
                budget.geometry_max_seconds,
                budget.seed + result.sizing_evaluations * self.geometry_config.steps_per_episode,
            )
            result.sizing_evaluations += 1
            result.geometry_calls += outcome.calls
            result.lp_calls += outcome.lp_calls
            result.size_trials += outcome.trials
            valid = outcome.layout is not None and check_layout(problem, outcome.layout).is_feasible
            cost = objective.measure(outcome.layout)[0] if valid else math.inf
            if valid and cost < result.best_cost - 1e-12:
                result.best_cost = float(cost)
                result.layout = outcome.layout.copy()
            return True

        if not evaluate(final_environment.root):
            result.status = "budget_exhausted"
            result.stop_reason = "max_seconds"
            result.elapsed_seconds = time.perf_counter() - started
            return result
        final_environment.set_baseline(result.layout)
        for individual in finalist_individuals:
            if result.sizing_evaluations >= budget.max_sizing_evaluations:
                break
            raw = decode_raw(
                problem,
                individual.topology,
                sizes,
                reference_xy,
            )
            if raw is None:
                continue
            node = SimpleNamespace(
                topology=individual.topology,
                raw=raw,
                raw_cost=individual.raw_cost,
                depth=0,
            )
            if not evaluate(node):
                break
        result.stop_reason = (
            "completed" if time.perf_counter() < deadline else "max_seconds"
        )
        result.elapsed_seconds = time.perf_counter() - started
        return result
