"""Use the same topology prefix for two time-matched geometry allocations."""

import time

import numpy as np

from project.ml.initial_placement.experiments.versions.v020_refined_reference.kernels import LayoutQuality
from project.ml.initial_placement.experiments.versions.v020_refined_reference.polish import primitives
from project.ml.initial_placement.experiments.versions.v045_measured_geometry_budget.geometry import refine_a
from project.ml.layout_refinement.geometry import check_layout
from ..v052_legalize_topology_geometry_ab.pipeline import geometry_a
from ..v057_shared_geometry_budget.search import WORK_FIELDS, _candidate_rank, screen


RAW_ALLOCATIONS = {"raw_three": 3, "raw_one": 1}
WORK = (*WORK_FIELDS, "shape_modes", "shape_accepts")


def full_a(problem, layout, neural):
    started = time.perf_counter()
    result = geometry_a(problem, layout, neural)
    winner = result.layout
    if not check_layout(problem, winner).is_feasible:
        winner = layout
    seconds = time.perf_counter() - started
    shape = result.diagnostics["neighborhood"]
    return winner, {
        "budget_seconds": seconds, "refine_seconds": seconds, "geometry_seconds": seconds,
        "topology_seconds": 0., "overrun_seconds": 0., "a_calls": 1, "fast_scores": 0,
        "qp_seconds": result.diagnostics["polish"]["seconds"], "shape_seconds": shape["seconds"],
        "shape_modes": len(shape["stages"]), "shape_accepts": shape["accepted"],
    }


def refine_raw(problem, layout, neural, reference, plan, method, seed=0, screened=None):
    maximum = RAW_ALLOCATIONS[method]
    started = time.perf_counter()
    layout = np.asarray(layout, dtype=np.float64)
    if not check_layout(problem, layout).is_feasible:
        raise ValueError("expected hard-feasible legalized rectangles")
    paid = screened.seconds if screened is not None else 0.
    if screened is None:
        screened = screen(problem, layout, reference, plan, seed)
    finalists = screened.finalists[:maximum]
    seconds = plan.seconds_per_block * problem.block_count
    deadline = started + seconds - paid
    shape_cap = (.0015 if maximum == 3 and finalists else .006) * problem.block_count
    quality = LayoutQuality(problem.area_targets, problem.constraints, problem.b2b_connectivity,
                            problem.p2b_connectivity, problem.pins_pos)
    stats = dict.fromkeys(WORK, 0)
    stats.update(screened.diagnostics)
    root = best = layout
    best_rank = None
    solutions = (layout, *finalists)
    for index, raw in enumerate(solutions):
        now = time.perf_counter()
        if now >= deadline:
            break
        slot_end = now + (deadline - now) / (len(solutions) - index)
        candidate, counts = refine_a(problem, raw, neural, quality, slot_end, plan.polish_fraction, shape_cap)
        for field, value in counts.items():
            stats[field] += value
        if index == 0:
            root = best = candidate
            before = primitives(root, quality)
            proxy = screened.objective.from_metrics(before[0], before[1], before[2] / quality.maximum)
            best_rank = (float(proxy), 1., 2.)
        elif time.perf_counter() < deadline:
            after = primitives(candidate, quality)
            rank = _candidate_rank(before, after, quality, screened.objective)
            if (rank is not None and rank < best_rank and check_layout(problem, candidate).is_feasible
                    and time.perf_counter() <= deadline):
                best, best_rank = candidate, rank
    elapsed = time.perf_counter() - started + paid
    stats.update(
        budget_seconds=seconds, refine_seconds=elapsed, overrun_seconds=max(0., elapsed - seconds),
        geometry_seconds=max(0., elapsed - stats["topology_seconds"]),
        finalists=len(finalists), replaced_root=best is not root,
        quality_bound=best_rank[1] if best_rank is not None else 1.,
    )
    return best, stats
