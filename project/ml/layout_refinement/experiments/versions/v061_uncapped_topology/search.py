"""Run the existing raw beam and cache identical full geometry evaluations."""

from copy import copy
from dataclasses import dataclass
import time

import numpy as np

from project.ml.initial_placement.experiments.versions.v020_refined_reference.kernels import LayoutQuality
from project.ml.initial_placement.experiments.versions.v020_refined_reference.polish import primitives
from project.ml.initial_placement.experiments.versions.v046_uncapped_geometry.geometry import full_a
from project.ml.layout_refinement.geometry import check_layout
from ..v003_topology_ppo.ecbl import Incompatible
from ..v011_guided_topology.search import GuidedSearchConfig, GuidedTopologyRefiner
from ..v013_calibrated_quality.environment import CalibratedEnvironment
from ..v013_calibrated_quality.objective import CalibratedObjective
from ..v018_graph_ppo.rollout import graph_rollout
from ..v057_shared_geometry_budget.search import _candidate_rank


WORK_LIMITS = (112, 1024)
FINALISTS = 5


class RawBeam:
    config = GuidedSearchConfig(use_policy=False)
    _children = GuidedTopologyRefiner._children
    _trim = GuidedTopologyRefiner._trim


def signature(layout):
    return np.round(layout, 8).tobytes()


def _beam(base, layout, limit, seed, finalists):
    started = time.perf_counter()
    env = copy(base)
    env.cache = base.cache.copy()
    env.invalid = base.invalid.copy()
    env.counts = base.counts.copy()
    env.sources = base.sources.copy()
    _, graph = graph_rollout(env, RawBeam(), limit, np.random.default_rng(seed),
                             stochastic=False, proposal_seed=seed)
    seen = {signature(layout), signature(env.root.raw)}
    picked = []
    for node in sorted(env.cache.values(), key=lambda n: (n.raw_cost, n.depth)):
        key = signature(node.raw)
        if key in seen or not check_layout(env.problem, node.raw).is_feasible:
            continue
        seen.add(key)
        picked.append(node.raw)
        if len(picked) == finalists:
            break
    return tuple(picked), {
        "seconds": time.perf_counter() - started, "fast_scores": graph["fast_scores"],
        "topology_trials": env.counts["topology_trials"], "expansions": graph["expansions"],
        "max_depth": graph["max_depth"], "search_cache_sha256": graph["cache_sha256"],
    }


def search(problem, layout, reference, seed):
    started = time.perf_counter()
    objective = CalibratedObjective(problem, reference)
    failure = None
    try:
        base = CalibratedEnvironment(problem, layout, 2., None, objective=objective)
    except (Incompatible, ValueError) as error:
        base, failure = None, str(error)
    encoding = time.perf_counter() - started
    if base is None:
        empty = {"seconds": 0., "fast_scores": 0, "topology_trials": 0, "expansions": 0, "max_depth": 0}
        return objective, layout, encoding, failure, {limit: ((), empty) for limit in WORK_LIMITS}
    decoded = base.root.raw if check_layout(problem, base.root.raw).is_feasible else layout
    beams = {limit: _beam(base, layout, limit, seed, count)
             for limit, count in zip(WORK_LIMITS, (1, FINALISTS))}
    return objective, decoded, encoding, failure, beams


@dataclass(frozen=True)
class Endpoint:
    layout: np.ndarray
    values: tuple
    work: dict


class GeometryPool:
    def __init__(self, problem, neural):
        started = time.perf_counter()
        self.problem, self.neural = problem, neural
        self.quality = LayoutQuality(problem.area_targets, problem.constraints, problem.b2b_connectivity,
                                    problem.p2b_connectivity, problem.pins_pos)
        self.cache = {}
        self.setup_seconds = time.perf_counter() - started

    def evaluate(self, raw):
        started = time.perf_counter()
        raw = np.asarray(raw, dtype=np.float64)
        key = raw.tobytes()
        if key not in self.cache:
            if not check_layout(self.problem, raw).is_feasible:
                raise ValueError("geometry A requires a hard-feasible topology layout")
            layout, stats = full_a(self.problem, raw, self.neural, self.quality)
            fallback = not check_layout(self.problem, layout).is_feasible
            if fallback:
                layout = raw
            wire, area, soft = primitives(layout, self.quality)
            self.cache[key] = Endpoint(layout, (float(wire), float(area), int(soft)), {
                **stats, "seconds": time.perf_counter() - started, "fallback": bool(fallback),
            })
        return self.cache[key]

    def guarded_choice(self, origin, options, objective):
        wire, area, soft = origin.values
        best_rank = (float(objective.from_metrics(wire, area, soft / self.quality.maximum)), 1., 2.)
        best = origin
        eligible = []
        for candidate in options:
            rank = _candidate_rank(origin.values, candidate.values, self.quality, objective)
            if rank is not None:
                eligible.append(candidate)
                if rank < best_rank:
                    best, best_rank = candidate, rank
        return best, eligible
