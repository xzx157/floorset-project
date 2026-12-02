"""Choose ECBL expansions on legalizer output, then evaluate finalists with A."""

from copy import copy
from dataclasses import dataclass, field
import math
import time

import numpy as np

from project.ml.initial_placement.experiments.versions.v020_refined_reference.kernels import LayoutQuality
from project.ml.initial_placement.experiments.versions.v020_refined_reference.polish import (
    primitives, quality_bound,
)
from project.ml.layout_refinement.geometry import check_layout
from ..v003_topology_ppo.ecbl import Incompatible
from ..v013_calibrated_quality.environment import CalibratedEnvironment
from ..v013_calibrated_quality.objective import CalibratedObjective
from ..v052_legalize_topology_geometry_ab.pipeline import geometry_a


ACTIONS = ("raw", "contacts", "breadth")
FEATURES = (
    "blocks", "remaining", "fast_scores", "frontier", "best_raw_gain",
    "root_boundary", "root_grouping", "root_mib",
    "parent_gap", "parent_depth", "extent_x", "extent_y", "wire",
    "parent_boundary", "parent_grouping", "pulls", "mean_raw_gain",
)


@dataclass(frozen=True)
class SearchBudget:
    expansions: int = 4
    candidates_per_expansion: int = 28
    trials_per_expansion: int = 112
    finalists: int = 3
    polish_factor: float = .0004
    shape_factor: float = .0015

    def __post_init__(self):
        counts = (self.expansions, self.candidates_per_expansion, self.trials_per_expansion, self.finalists)
        if any(type(value) is not int or value < 0 for value in counts):
            raise ValueError("invalid topology or finalist budget")
        if not all(math.isfinite(value) and value >= 0. for value in (self.polish_factor, self.shape_factor)):
            raise ValueError("invalid A budget")


@dataclass(frozen=True)
class SearchState:
    environment: CalibratedEnvironment
    expanded: frozenset = frozenset()
    actions: tuple = ()
    pulls: np.ndarray = field(default_factory=lambda: np.zeros(len(ACTIONS), dtype=int))
    gains: np.ndarray = field(default_factory=lambda: np.zeros(len(ACTIONS)))


@dataclass(frozen=True)
class Observation:
    parents: tuple
    features: np.ndarray
    mask: np.ndarray


class TopologySearch:
    def __init__(self, problem, legal_layout, objective, budget, seed):
        if not check_layout(problem, legal_layout).is_feasible:
            raise ValueError("topology search requires a hard-feasible legalizer output")
        self.problem, self.layout, self.budget, self.seed = problem, legal_layout, budget, int(seed)
        self.initial, self.failure = None, None
        if not problem.block_count or not budget.expansions or not budget.finalists:
            return
        try:
            env = CalibratedEnvironment(problem, legal_layout, 2., None, objective=objective)
        except (Incompatible, ValueError) as error:
            self.failure = str(error)
            return
        self.initial = SearchState(env)

    @staticmethod
    def raw_key(node):
        return node.raw_cost, node.depth

    def observe(self, state):
        env = state.environment
        features = np.zeros((len(ACTIONS), len(FEATURES)), dtype=np.float64)
        mask = np.zeros(len(ACTIONS), dtype=bool)
        available = [node for key, node in env.cache.items() if key not in state.expanded]
        if len(state.actions) >= self.budget.expansions or not available:
            return Observation((), features, mask)
        raw = min(available, key=self.raw_key)
        contacts = min(available, key=lambda node: (node.snapshot.features[9:11].sum(), *self.raw_key(node)))
        breadth = min(available, key=lambda node: (node.depth, node.raw_cost))
        parents = (raw, contacts, breadth)
        best = min(node.raw_cost for node in env.cache.values())
        root = env.root.snapshot.features
        budget = self.budget
        max_scores = max(1, budget.expansions * budget.candidates_per_expansion)
        common = [
            self.problem.block_count / 120.,
            (budget.expansions - len(state.actions)) / budget.expansions,
            env.counts["fast_scores"] / max_scores,
            len(available) / max_scores,
            math.log(env.root.raw_cost / best),
            *root[9:12],
        ]
        seen = set()
        for action, parent in enumerate(parents):
            local = parent.snapshot.features
            features[action] = [
                *common, math.log(parent.raw_cost / best), parent.depth / budget.expansions,
                local[1], local[2], local[4], local[9], local[10],
                state.pulls[action] / budget.expansions,
                state.gains[action] / max(1, state.pulls[action]),
            ]
            if parent.topology not in seen:
                mask[action] = True
                seen.add(parent.topology)
        return Observation(parents, features, mask)

    def expand(self, state, menu, action):
        if not menu.mask[action]:
            raise ValueError("unavailable topology expansion")
        # Branches share read-only nodes, but every mutable search table belongs to one path.
        env = copy(state.environment)
        env.cache = env.cache.copy()
        env.invalid = env.invalid.copy()
        env.counts = env.counts.copy()
        env.sources = env.sources.copy()
        parent = menu.parents[action]
        before = min(node.raw_cost for node in env.cache.values())
        env.candidates(
            parent,
            self.budget.candidates_per_expansion,
            16,
            env.counts["topology_trials"] + self.budget.trials_per_expansion,
            env.counts["fast_scores"] + self.budget.candidates_per_expansion,
            np.random.default_rng(self.seed + 104729 * len(state.actions)),
            lambda: False,
        )
        after = min(node.raw_cost for node in env.cache.values())
        pulls, gains = state.pulls.copy(), state.gains.copy()
        pulls[action] += 1
        gains[action] += math.log(before / after)
        return SearchState(env, state.expanded | {parent.topology}, (*state.actions, action), pulls, gains)

    def rollout(self, control, policy=None):
        state = self.initial
        if state is None:
            return None
        while True:
            menu = self.observe(state)
            if not menu.mask.any():
                return state
            if control == "raw":
                action = 0
            elif control == "adaptive":
                action = adaptive_action(state, menu)
            else:
                if policy is None:
                    raise ValueError("a fitted policy is required")
                action = policy.choose(menu.features, menu.mask)
            state = self.expand(state, menu, action)

    def finalists(self, state):
        if state is None:
            return []
        env = state.environment
        seen = {np.round(self.layout, 8).tobytes()}
        picked = []
        for node in sorted(env.cache.values(), key=self.raw_key):
            if node is env.root:
                continue
            key = np.round(node.raw, 8).tobytes()
            if key in seen or not check_layout(self.problem, node.raw).is_feasible:
                continue
            seen.add(key)
            picked.append(node.raw)
            if len(picked) == self.budget.finalists:
                break
        return picked


def adaptive_action(state, menu):
    average = state.gains / np.maximum(1, state.pulls)
    bonus = .02 * np.sqrt(np.log(2. + len(state.actions)) / (1. + state.pulls))
    return int(np.argmax(np.where(menu.mask, average + bonus, -np.inf)))


@dataclass(frozen=True)
class Endpoint:
    layout: np.ndarray
    metrics: tuple | None
    proxy: float
    seconds: float


@dataclass(frozen=True)
class Selection:
    winner: Endpoint
    root: Endpoint
    candidates: tuple
    ratio: float

    def diagnostics(self):
        return {
            "a_calls": 1 + len(self.candidates),
            "a_seconds": self.root.seconds + sum(item.seconds for item in self.candidates),
            "initial_a": self.root.metrics, "selected_a": self.winner.metrics,
            "replaced_root": self.winner is not self.root, "quality_bound": self.ratio,
        }


class GeometrySelection:
    """Evaluate identical candidates once during paired replay and internal audits."""

    def __init__(self, problem, legal_layout, neural, objective, budget):
        self.problem, self.neural = problem, neural
        self.objective, self.budget = objective, budget
        self.quality = LayoutQuality(problem.area_targets, problem.constraints,
                                    problem.b2b_connectivity, problem.p2b_connectivity, problem.pins_pos)
        root = self.evaluate(legal_layout)
        self.root = root if root.metrics is not None else self.measure(legal_layout, root.seconds)
        self.cache = {}

    def measure(self, layout, seconds):
        layout = np.asarray(layout, dtype=np.float64).copy()
        layout.setflags(write=False)
        if not check_layout(self.problem, layout).is_feasible:
            return Endpoint(layout, None, math.inf, seconds)
        wire, area, soft = primitives(layout, self.quality)
        metrics = float(wire), float(area), int(soft)
        proxy = float(self.objective.from_metrics(wire, area, soft / self.quality.maximum))
        return Endpoint(layout, metrics, proxy, seconds)

    def evaluate(self, raw):
        started = time.perf_counter()
        output = geometry_a(
            self.problem, raw, self.neural,
            polish_budget_factor=self.budget.polish_factor,
            shape_budget_factor=self.budget.shape_factor,
        )
        return self.measure(output.layout, time.perf_counter() - started)

    def choose(self, finalists):
        candidates = []
        before = self.root.metrics
        best, best_key = self.root, (self.root.proxy, 1., 2.)
        for raw in finalists:
            key = raw.tobytes()
            if key not in self.cache:
                self.cache[key] = self.evaluate(raw)
            candidate = self.cache[key]
            candidates.append(candidate)
            after = candidate.metrics
            if after is None:
                continue
            bound = quality_bound(before, after, self.quality.maximum)
            gain = (after[0] < before[0] * (1. - 1e-8) or after[1] < before[1] * (1. - 1e-8)
                    or after[2] < before[2])
            ratios = (after[0] / before[0] if before[0] else 1.) + after[1] / before[1]
            rank = (candidate.proxy, bound, ratios)
            if gain and bound <= 1. + 2e-9 and rank < best_key:
                best, best_key = candidate, rank
        return Selection(best, self.root, tuple(candidates), best_key[1])


@dataclass(frozen=True)
class RefinedLayout:
    layout: np.ndarray
    diagnostics: dict
    schema_version: str = "topology_a_q/v1"


def search_diagnostics(search, state):
    return {
        "actions": [] if state is None else [ACTIONS[action] for action in state.actions],
        "fast_scores": 0 if state is None else state.environment.counts["fast_scores"],
        "topology_trials": 0 if state is None else state.environment.counts["topology_trials"],
        "encoding_error": search.failure,
    }


def refine(problem, legal_layout, neural, reference, policy, budget=SearchBudget(), seed=0):
    if not problem.block_count:
        return RefinedLayout(np.empty((0, 4)), {"a_calls": 0, "fast_scores": 0})
    started = time.perf_counter()
    objective = CalibratedObjective(problem, reference)
    search = TopologySearch(problem, legal_layout, objective, budget, seed)
    state = search.rollout("q", policy)
    finalists = search.finalists(state)
    searched = time.perf_counter()
    geometry = GeometrySelection(problem, legal_layout, neural, objective, budget)
    selection = geometry.choose(finalists)
    return RefinedLayout(selection.winner.layout, {
        **search_diagnostics(search, state), **selection.diagnostics(),
        "topology_seconds": searched - started, "geometry_seconds": time.perf_counter() - searched,
    })
