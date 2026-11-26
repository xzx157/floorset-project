"""Evaluate the frozen uncapped topology strategies with one geometry cache."""

from dataclasses import dataclass
import hashlib
import time

import numpy as np

from project.ml.layout_refinement.geometry import check_layout
from ..v003_topology_ppo.ecbl import Incompatible
from ..v013_calibrated_quality.environment import CalibratedEnvironment
from ..v013_calibrated_quality.objective import CalibratedObjective
from ..v018_graph_ppo.rollout import graph_rollout
from ..v055_topology_a_q.search import SearchBudget, TopologySearch, search_diagnostics
from ..v061_uncapped_topology.search import GeometryPool, RawBeam, _beam, signature
from ..v062_wide_uncapped_topology.audit import finalists


PRIMARY = "guard1024_top16"
BEAM_SEED = 20261011
Q_SEED = 0
TOP5 = 5
WIDE = 16
NO_SEARCH = {"seconds": 0., "fast_scores": 0, "topology_trials": 0}


@dataclass(frozen=True)
class Portfolio:
    layouts: tuple
    methods: dict
    searches: dict
    shortlist: tuple
    legalizer_sha256: str


def compare(problem, layout, neural, reference, policies):
    started = time.perf_counter()
    objective = CalibratedObjective(problem, reference)
    objective_seconds = time.perf_counter() - started
    failure = None
    try:
        base = CalibratedEnvironment(problem, layout, 2., None, objective=objective)
    except (Incompatible, ValueError) as error:
        base = None
        failure = str(error)
    encoding_seconds = time.perf_counter() - started

    pool = GeometryPool(problem, neural)
    root = pool.evaluate(layout)
    indices, methods = {}, {}

    def index(point):
        return indices.setdefault(id(point), len(indices))

    def record(name, winner, points, search_work, choice_seconds=0.):
        unique = {id(point): point for point in points}.values()
        work = [point.work for point in unique]
        methods[name] = {
            "endpoint": index(winner), "changed": winner is not root,
            "a_calls": len(work), "geometry_seconds": pool.setup_seconds + sum(row["seconds"] for row in work),
            "qp_calls": sum(row["qp_calls"] for row in work),
            "shape_modes": sum(row["shape_modes"] for row in work),
            "geometry_fallbacks": sum(row["fallback"] for row in work),
            "topology_seconds": search_work["seconds"], "selection_seconds": choice_seconds,
            "fast_scores": search_work["fast_scores"], "topology_trials": search_work["topology_trials"],
        }

    def guard(name, candidates, search_work):
        began = time.perf_counter()
        winner, _ = pool.guarded_choice(root, candidates, objective)
        record(name, winner, (root, *candidates), search_work, time.perf_counter() - began)

    record("direct", root, (root,), NO_SEARCH)
    decoded = root
    if base is not None and signature(base.root.raw) != signature(layout):
        if check_layout(problem, base.root.raw).is_feasible:
            decoded = pool.evaluate(base.root.raw)
    record("decoded", decoded, (decoded,), {**NO_SEARCH, "seconds": encoding_seconds})

    short, wide = (), ()
    work112, work1024 = NO_SEARCH, NO_SEARCH
    seed = BEAM_SEED + problem.block_count
    if base is not None:
        short, work112 = _beam(base, layout, 112, seed, 1)
        began = time.perf_counter()
        _, graph = graph_rollout(base, RawBeam(), 1024, np.random.default_rng(seed),
                                 stochastic=False, proposal_seed=seed)
        wide = finalists(base, layout)
        work1024 = {
            "seconds": time.perf_counter() - began, "fast_scores": graph["fast_scores"],
            "topology_trials": base.counts["topology_trials"], "expansions": graph["expansions"],
            "max_depth": graph["max_depth"], "search_cache_sha256": graph["cache_sha256"],
        }
    beam112 = {**work112, "seconds": encoding_seconds + work112["seconds"]}
    beam1024 = {**work1024, "seconds": encoding_seconds + work1024["seconds"]}
    short_points = tuple(pool.evaluate(candidate) for candidate in short)
    wide_points = tuple(pool.evaluate(candidate) for candidate in wide)
    for limit, points, work in ((112, short_points, beam112), (1024, wide_points, beam1024)):
        first = points[0] if points else root
        record(f"raw{limit}", first, (first,), work)
        guard(f"guard{limit}", points[:1], work)
    guard("guard1024_top5", wide_points[:TOP5], beam1024)
    guard(PRIMARY, wide_points, beam1024)
    shortlist = (index(root), *(index(point) for point in wide_points))

    began = time.perf_counter()
    q_search = TopologySearch(problem, layout, objective, SearchBudget(), Q_SEED)
    q_setup = objective_seconds + (time.perf_counter() - began)
    q_details = {}
    for name, policy in policies.items():
        began = time.perf_counter()
        state = q_search.rollout("raw" if policy is None else "q", policy)
        candidates = q_search.finalists(state)
        work = {**search_diagnostics(q_search, state), "seconds": q_setup + (time.perf_counter() - began)}
        points = tuple(pool.evaluate(candidate) for candidate in candidates)
        guard(name, points, work)
        q_details[name] = {**work, "finalists": [index(point) for point in points]}

    layouts = [None] * len(pool.cache)
    for point in pool.cache.values():
        layouts[index(point)] = point.layout
    searches = {"encoding_error": failure, "112": beam112, "1024": beam1024, "q": q_details}
    return Portfolio(tuple(layouts), methods, searches, shortlist, hashlib.sha256(layout.tobytes()).hexdigest())
