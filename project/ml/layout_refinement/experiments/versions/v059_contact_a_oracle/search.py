"""Build distinct legal contact proposals and charge their geometry paths."""

from dataclasses import dataclass
import hashlib
import time

import numpy as np

from project.ml.initial_placement.experiments.versions.v020_refined_reference.kernels import LayoutQuality
from project.ml.initial_placement.experiments.versions.v045_measured_geometry_budget.geometry import refine_a
from project.ml.layout_refinement.geometry import check_layout
from ..v013_calibrated_quality.objective import CalibratedObjective
from ..v048_operator_q.search import GeometrySearch, OperatorConfig
from ..v050_residual_contacts.search import ContactSearch


FAMILIES = ("boundary", "grouping")
MENU_FRACTION = .04
TRIALS_PER_FAMILY = 128
GEOMETRY_FIELDS = ("a_calls", "qp_calls", "shape_calls", "shape_modes", "shape_accepts")
FEATURES = (
    "blocks", "depth", "layout_energy", "wire_gap", "area_gap", "aspect", "fill",
    "missed_boundary", "disconnected_groups", "mib", "preplaced", "grouped", "boundary_blocks",
    "delta_energy", "delta_wire", "delta_area", "delta_boundary", "delta_grouping", "delta_mib",
    "changed_blocks", "boundary_action", "grouping_action",
)


def layout_key(layout):
    return hashlib.sha256(np.round(layout, 9).tobytes()).hexdigest()


class TargetedRepair(ContactSearch):
    def __init__(self, geometry, family):
        super().__init__(geometry)
        self.family = family

    def targets(self, state):
        boundary = self.family == "boundary"
        return [target for target in super().targets(state) if (not target[2]) == boundary]

    def improves(self, before, after):
        if self.family == "boundary":
            return after.metrics.boundary_misses.sum() < before.metrics.boundary_misses.sum()
        return after.metrics.grouping < before.metrics.grouping


@dataclass(frozen=True)
class Menu:
    choices: dict
    seconds: float
    trials: int
    targets: dict


class ContactEnvironment:
    def __init__(self, problem, reference, layout):
        started = time.perf_counter()
        if not check_layout(problem, layout).is_feasible:
            raise ValueError("contact search requires a hard-feasible legalized layout")
        self.problem = problem
        self.objective = CalibratedObjective(problem, reference)
        self.geometry = GeometrySearch(problem, self.objective, OperatorConfig())
        self.quality = LayoutQuality(problem.area_targets, problem.constraints, problem.b2b_connectivity,
                                     problem.p2b_connectivity, problem.pins_pos)
        self.repairs = {family: TargetedRepair(self.geometry, family) for family in FAMILIES}
        self.root = self.geometry.start(layout)
        self.setup_seconds = time.perf_counter() - started

    def menu(self, state, budget, order=FAMILIES):
        started = time.perf_counter()
        end = started + budget
        choices, targets = {}, {}
        fingerprints = {layout_key(state.layout)}
        trials = 0
        if self.problem.block_count < 2:
            return Menu(choices, time.perf_counter() - started, trials, targets)
        for index, family in enumerate(order):
            now = time.perf_counter()
            if now >= end:
                break
            repair = self.repairs[family]
            deadline = now + (end - now) / (len(order) - index)
            candidate, used, count, _ = repair.best_repair(state, TRIALS_PER_FAMILY, deadline)
            trials += used
            targets[family] = count
            if candidate is not state and repair.improves(state, candidate):
                fingerprint = layout_key(candidate.layout)
                if fingerprint not in fingerprints:
                    choices[family] = candidate
                    fingerprints.add(fingerprint)
        return Menu(choices, time.perf_counter() - started, trials, targets)

    def features(self, state, candidate, family, depth):
        base, proposed = state.metrics, candidate.metrics
        n = self.problem.block_count
        normalization = self.geometry.data.soft_maximum
        flags = self.problem.constraints
        width, height = base.high - base.low
        return np.asarray([
            n / 120., depth / 2., state.energy,
            base.wire / self.objective.wire_reference, base.area / self.objective.area_reference,
            np.log(width / height), self.problem.area_targets.sum() / base.area,
            base.boundary_misses.sum() / normalization, base.grouping / normalization,
            state.mib / normalization, (flags[:, 1] > 0).mean(), (flags[:, 3] > 0).mean(),
            (flags[:, 4] > 0).mean(), state.energy - candidate.energy,
            (proposed.wire - base.wire) / self.objective.wire_reference,
            (proposed.area - base.area) / self.objective.area_reference,
            (proposed.boundary_misses.sum() - base.boundary_misses.sum()) / normalization,
            (proposed.grouping - base.grouping) / normalization, (candidate.mib - state.mib) / normalization,
            np.any(abs(state.layout - candidate.layout) > 1e-8, axis=1).sum() / n,
            family == "boundary", family == "grouping",
        ], dtype=np.float64)

    def finish(self, state, neural, total, polish_fraction, spent):
        started = time.perf_counter()
        remaining = total - spent
        work = dict.fromkeys(GEOMETRY_FIELDS, 0)
        layout = state.layout
        if remaining > 0.:
            layout, stats = refine_a(
                self.problem, state.layout, neural, self.quality, started + remaining,
                polish_fraction, .006 * self.problem.block_count,
            )
            work.update({field: stats[field] for field in work})
        if not check_layout(self.problem, layout).is_feasible:
            layout = state.layout
        elapsed = time.perf_counter() - started + spent
        work.update(seconds=elapsed, menu_seconds=spent, overrun_seconds=max(0., elapsed - total))
        return layout, work
