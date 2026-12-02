"""Select three finalists from the same frozen four-step raw search."""

from copy import copy
from dataclasses import dataclass, replace
import time

from ..v013_calibrated_quality.objective import CalibratedObjective
from ..v053_topology_a_ranker.collection import SNAPSHOT_NAMES
from ..v055_topology_a_q.search import SearchBudget, TopologySearch, search_diagnostics


BUDGET = SearchBudget()
SEARCH_SEED = 0
BOUNDARY = SNAPSHOT_NAMES.index("boundary_relative")
GROUPING = SNAPSHOT_NAMES.index("grouping_relative")


@dataclass(frozen=True)
class Menu:
    objective: CalibratedObjective
    candidates: tuple
    raw: tuple
    diversified: tuple
    nominations: tuple
    search: dict
    raw_select_seconds: float
    diversified_select_seconds: float


def diverse_indices(candidates):
    """Nominate each constraint independently and fill collisions in raw order."""
    if not candidates:
        return (), ()
    order = range(len(candidates))
    boundary = min(order, key=lambda i: candidates[i].snapshot.features[BOUNDARY])
    grouping = min(order, key=lambda i: candidates[i].snapshot.features[GROUPING])
    nominations = (0, boundary, grouping)
    fill = dict.fromkeys((*nominations, *order[:BUDGET.finalists]))
    return tuple(fill)[:BUDGET.finalists], nominations


def make_menu(problem, layout, reference):
    started = time.perf_counter()
    objective = CalibratedObjective(problem, reference)
    search = TopologySearch(problem, layout, objective, BUDGET, SEARCH_SEED)
    state = search.rollout("raw")
    diagnostics = search_diagnostics(search, state)
    diagnostics["seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    baseline = search.finalists(state)
    raw_seconds = time.perf_counter() - started

    started = time.perf_counter()
    candidates = ()
    if state is not None:
        nodes = state.environment.cache.values()
        scan = copy(search)
        scan.budget = replace(BUDGET, finalists=len(nodes))
        by_layout = {id(node.raw): node for node in nodes}
        candidates = tuple(by_layout[id(raw)] for raw in scan.finalists(state))
    chosen, nominations = diverse_indices(candidates)
    raw_indices = tuple(range(len(baseline)))
    if len(chosen) != len(baseline) or any(
        candidates[i].raw is not layout for i, layout in zip(raw_indices, baseline)
    ):
        raise RuntimeError("the full cache does not preserve the original raw finalists")
    return Menu(objective, candidates, raw_indices, chosen, nominations, diagnostics,
                raw_seconds, time.perf_counter() - started)
