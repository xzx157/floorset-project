"""Budgeted one-axis refinement with reference-independent quality protection."""

from dataclasses import dataclass
import math
import time

import numpy as np

from project.ml.initial_placement.experiments.versions.v020_refined_reference.kernels import LayoutQuality
from project.ml.initial_placement.experiments.versions.v020_refined_reference.legalize import snap_tree
from project.ml.initial_placement.experiments.versions.v020_refined_reference.polish import (
    contact_tree, quality_bound,
)
from project.ml.layout_refinement.geometry import check_layout
from ..v013_calibrated_quality.objective import CalibratedObjective
from ..v048_operator_q.search import GeometrySearch, OperatorConfig, OperatorResult
from .lp import AxisProblem


ACTIONS = ("x_wire", "y_wire", "x_area", "y_area", "x_repair", "y_repair")
FEATURES = (
    "blocks", "estimated_wire_gap", "estimated_area_gap", "aspect", "density",
    "boundary", "grouping", "mib", "movable", "remaining",
) + tuple(f"{axis}_{feature}" for axis in "xy"
          for feature in ("slack", "wire_pressure", "wire_share", "has_repair", "repair_distance"))
FEATURES += tuple(f"tried_{name}" for name in ACTIONS)


@dataclass(frozen=True)
class AxisConfig:
    calls: int = 4
    max_seconds: float = .30
    per_lp_seconds: float = .08

    def __post_init__(self):
        if type(self.calls) is not int or self.calls < 0:
            raise ValueError("invalid axis move budget")
        if not all(math.isfinite(value) and value >= 0 for value in
                   (self.max_seconds, self.per_lp_seconds)):
            raise ValueError("invalid axis search time limit")


@dataclass(frozen=True)
class Menu:
    axes: tuple
    features: np.ndarray
    mask: np.ndarray


def primitives(state):
    metrics = state.metrics
    return (metrics.wire, metrics.area,
            int(metrics.boundary_misses.sum()) + metrics.grouping + state.mib)


class AxisSearch:
    def __init__(self, problem, reference, config, references=None):
        self.problem, self.config = problem, config
        self.objective = CalibratedObjective(problem, reference, references=references)
        self.geometry = GeometrySearch(problem, self.objective, OperatorConfig())
        self.groups = LayoutQuality(problem.area_targets, problem.constraints,
                                    problem.b2b_connectivity, problem.p2b_connectivity,
                                    problem.pins_pos)
        self.soft_maximum = self.geometry.data.soft_maximum

    def observe(self, state, tried):
        layout, metrics = state.layout, state.metrics
        tree, connected = contact_tree(layout, self.groups)
        scale = self.objective.scale
        axes = tuple(AxisProblem(i, layout, metrics, self.problem, scale, tree, connected)
                     for i in range(2))
        desired = self.geometry._wire_targets(layout[:, :2] + .5 * layout[:, 2:])
        wire_total = sum(axis.wire_axis for axis in axes)
        features = [
            len(layout) / 120, np.log(max(metrics.wire / self.objective.wire_reference, 1e-8)),
            np.log(metrics.area / self.objective.area_reference),
            math.log(axes[0].span / axes[1].span),
            float(layout[:, 2:].prod(axis=1).sum() / metrics.area),
            metrics.boundary_misses.sum() / self.soft_maximum,
            metrics.grouping / self.soft_maximum, state.mib / self.soft_maximum,
            float(self.geometry.movable.mean()),
            max(0, (self.config.calls - tried.sum()) / max(self.config.calls, 1)),
        ]
        for axis in axes:
            features.extend(axis.slack(desired, self.geometry.weight, self.objective.wire_reference))
            features.extend((axis.wire_axis / max(wire_total, 1e-12),
                             int(axis.repair is not None), axis.repair[0] if axis.repair else 0.))
        features.extend(tried.tolist())
        mask = np.array([True, True, True, True, axes[0].repair is not None,
                         axes[1].repair is not None]) & ~tried
        mask &= self.geometry.movable.any() and tried.sum() < self.config.calls
        return Menu(axes, np.array(features, dtype=np.float64), mask)

    def transition(self, state, menu, action, deadline, diagnostics):
        if not menu.mask[action]:
            raise ValueError("unavailable axis move")
        goal = ACTIONS[action].split("_", 1)[1]
        axis = menu.axes[action % 2]
        layout, tree, status = axis.solve(goal, self.soft_maximum,
                                         min(deadline, time.perf_counter() + self.config.per_lp_seconds),
                                         diagnostics)
        if layout is None:
            return state, status
        before = primitives(state)
        best = None
        candidates = [layout]
        if len(tree):
            candidates.append(snap_tree(layout, self.problem.constraints, tree))
        for candidate in candidates:
            if not check_layout(self.problem, candidate).is_feasible:
                continue
            successor = self.geometry.start(candidate)
            after = primitives(successor)
            if goal == "repair" and after[2] >= before[2]:
                continue
            progress = (after[2] < before[2] or after[0] < before[0] * (1. - 1e-7)
                        or after[1] < before[1] * (1. - 1e-7))
            ratio = quality_bound(before, after, self.soft_maximum)
            if progress and ratio <= 1. + 2e-9 and (best is None or successor.energy < best.energy):
                best = successor
        return (best, "accepted") if best is not None else (state, "no_gain")


def deterministic_action(menu):
    available = np.flatnonzero(menu.mask)
    # Repair the closest feasible-looking contact before wire/area passes.
    repairs = available[available >= 4]
    if len(repairs):
        return int(min(repairs, key=lambda a: menu.axes[a % 2].repair[0]))
    return int(available[0])


class AxisRefiner:
    def __init__(self, reference, policy=None):
        self.reference, self.policy = reference, policy

    def refine(self, problem, initial, config=AxisConfig(), *, references=None):
        started = time.perf_counter()
        deadline = started + config.max_seconds
        layout = np.array(initial.layout, dtype=np.float64, order="C", copy=True)
        if not problem.block_count:
            return OperatorResult(np.empty((0, 4)), {"steps": 0, "lp_calls": 0}, "axis_slack/v1")
        if initial.schema_version != 1 or not check_layout(problem, layout).is_feasible:
            raise ValueError("axis refinement requires a hard-feasible InitialPlacement v1")
        search = AxisSearch(problem, self.reference, config, references)
        state = search.geometry.start(layout)
        initial_metrics = primitives(state)
        tried = np.zeros(len(ACTIONS), dtype=bool)
        diagnostics = {"lp_calls": 0, "actions": []}
        while tried.sum() < config.calls and time.perf_counter() < deadline and config.per_lp_seconds > 0.:
            menu = search.observe(state, tried)
            if not menu.mask.any():
                break
            action = (deterministic_action(menu) if self.policy is None else
                      self.policy.choose(menu.features, menu.mask))
            state, status = search.transition(state, menu, action, deadline, diagnostics)
            tried[action] = True
            diagnostics["actions"].append({"name": ACTIONS[action], "status": status})
        diagnostics.update(steps=int(tried.sum()), initial=initial_metrics, best=primitives(state),
                           seconds=time.perf_counter() - started)
        return OperatorResult(state.layout, diagnostics, "axis_slack/v1")
