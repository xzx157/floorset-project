"""Share a per-case deadline across raw topology search and legacy geometry."""

from dataclasses import dataclass
import math
import time

import numpy as np

from project.ml.initial_placement.experiments.versions.v020_refined_reference.kernels import LayoutQuality
from project.ml.initial_placement.experiments.versions.v020_refined_reference.polish import primitives, quality_bound
from project.ml.initial_placement.experiments.versions.v044_shared_geometry_budget.geometry import refine_a
from project.ml.layout_refinement.geometry import check_layout
from ..v013_calibrated_quality.objective import CalibratedObjective
from ..v055_topology_a_q.search import SearchBudget, TopologySearch


MODES = ("direct", "raw_three", "raw_one")
TOPOLOGY_BUDGET = SearchBudget()
WORK_FIELDS = ("expansions", "fast_scores", "topology_trials", "a_calls", "qp_calls",
               "qp_seconds", "shape_calls", "shape_seconds", "shape_late")


@dataclass(frozen=True)
class BudgetPlan:
    seconds_per_block: float
    polish_seconds_per_block: float
    topology_fraction: float = .30

    def __post_init__(self):
        if (not math.isfinite(self.seconds_per_block)
                or not 0. < self.polish_seconds_per_block < self.seconds_per_block
                or not 0. <= self.topology_fraction < 1.):
            raise ValueError("invalid shared geometry budget")

    @property
    def polish_fraction(self):
        return self.polish_seconds_per_block / self.seconds_per_block


@dataclass(frozen=True)
class Screening:
    finalists: tuple
    objective: CalibratedObjective
    diagnostics: dict

    @property
    def seconds(self):
        return self.diagnostics["topology_seconds"]


def screen(problem, layout, reference, plan, seed):
    started = time.perf_counter()
    deadline = started + plan.seconds_per_block * problem.block_count * plan.topology_fraction
    objective = CalibratedObjective(problem, reference)
    search = TopologySearch(problem, layout, objective, TOPOLOGY_BUDGET, seed)
    state = search.initial
    expanded = set()
    if state is not None:
        env = state.environment
        for step in range(TOPOLOGY_BUDGET.expansions):
            if time.perf_counter() >= deadline:
                break
            parents = [node for key, node in env.cache.items() if key not in expanded]
            if not parents:
                break
            parent = min(parents, key=search.raw_key)
            expanded.add(parent.topology)
            env.candidates(
                parent, TOPOLOGY_BUDGET.candidates_per_expansion, 16,
                env.counts["topology_trials"] + TOPOLOGY_BUDGET.trials_per_expansion,
                env.counts["fast_scores"] + TOPOLOGY_BUDGET.candidates_per_expansion,
                np.random.default_rng(seed + 104729 * step),
                lambda: time.perf_counter() >= deadline,
            )
        counts = env.counts
    else:
        counts = {"fast_scores": 0, "topology_trials": 0}
    finalists = tuple(search.finalists(state))
    return Screening(finalists, objective, {
        "expansions": len(expanded),
        "fast_scores": counts["fast_scores"],
        "topology_trials": counts["topology_trials"],
        "encoding_error": search.failure,
        "topology_seconds": time.perf_counter() - started,
    })


def _candidate_rank(before, after, quality, objective):
    bound = quality_bound(before, after, quality.maximum)
    improved = after[0] < before[0] * (1. - 1e-8) or after[1] < before[1] * (1. - 1e-8) or after[2] < before[2]
    if not improved or bound > 1. + 2e-9:
        return None
    ratios = (after[0] / before[0] if before[0] else 1.) + after[1] / before[1]
    proxy = float(objective.from_metrics(after[0], after[1], after[2] / quality.maximum))
    return proxy, bound, ratios


def refine(problem, layout, neural, reference, plan, mode, seed=0, screened=None):
    """Run a single deployment mode. A shared screen is charged at its measured cost."""
    if mode not in MODES or (mode == "direct" and screened is not None):
        raise ValueError("invalid geometry allocation")
    started = time.perf_counter()
    layout = np.asarray(layout, dtype=np.float64)
    if not check_layout(problem, layout).is_feasible:
        raise ValueError("expected hard-feasible legalized rectangles")

    seconds = problem.block_count * plan.seconds_per_block
    charged = screened.seconds if screened is not None else 0.
    stats = dict.fromkeys(WORK_FIELDS, 0)
    stats.update(encoding_error=None, topology_seconds=0.)
    finalists = ()
    if mode != "direct" and problem.block_count:
        if screened is None:
            screened = screen(problem, layout, reference, plan, seed)
        stats.update(screened.diagnostics)
        finalists = screened.finalists if mode == "raw_three" else screened.finalists[:1]
    deadline = started + seconds - charged
    shape_cap = (.0015 if mode == "raw_three" and finalists else .006) * problem.block_count
    quality = LayoutQuality(problem.area_targets, problem.constraints, problem.b2b_connectivity,
                            problem.p2b_connectivity, problem.pins_pos)
    root = best = layout
    best_rank = None
    inputs = (layout, *finalists)
    before = None
    for index, raw in enumerate(inputs):
        now = time.perf_counter()
        if now >= deadline:
            break
        slot_end = now + (deadline - now) / (len(inputs) - index)
        candidate, work = refine_a(problem, raw, neural, quality, slot_end, plan.polish_fraction, shape_cap)
        for key, count in work.items():
            stats[key] += count
        if index == 0:
            root = best = candidate
            if finalists:
                before = primitives(root, quality)
                proxy = float(screened.objective.from_metrics(before[0], before[1], before[2] / quality.maximum))
                best_rank = (proxy, 1., 2.)
        else:
            after = primitives(candidate, quality)
            rank = _candidate_rank(before, after, quality, screened.objective)
            if rank is not None and rank < best_rank and time.perf_counter() <= deadline:
                best, best_rank = candidate, rank
    elapsed = time.perf_counter() - started + charged
    stats.update(
        budget_seconds=seconds, refine_seconds=elapsed, overrun_seconds=max(0., elapsed - seconds),
        geometry_seconds=max(0., elapsed - stats["topology_seconds"]),
        finalists=len(finalists), replaced_root=best is not root,
        quality_bound=best_rank[1] if best_rank is not None else 1.,
    )
    return best, stats
