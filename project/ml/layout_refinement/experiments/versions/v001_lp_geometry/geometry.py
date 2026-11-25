"""Budgeted fixed-topology placement LP plus deterministic exact-area z trials."""

from __future__ import annotations

import math
import time
import warnings

import numpy as np
from scipy import sparse
from scipy import __version__ as scipy_version
from scipy.optimize import OptimizeWarning, linprog

from .checks import check_layout
from .contracts import GeometryConfig, GeometryResult, ProblemInput, array_copy
from .objective import InputObjective
from .topology import extract_topology, validate_topology


class _Expired(Exception):
    pass


class _LinearProgram:
    def __init__(self):
        self.cost, self.bounds = [], []
        self.rows, self.columns, self.values, self.upper = [], [], [], []

    def variable(self, cost=0.0, bounds=(0.0, None)):
        index = len(self.cost)
        self.cost.append(float(cost))
        self.bounds.append(bounds)
        return index

    def row(self, terms, upper):
        k = len(self.upper)
        for column, value in terms.items():
            if value:
                self.rows.append(k)
                self.columns.append(column)
                self.values.append(value)
        self.upper.append(float(upper))

    def solve(self, deadline, diagnostics):
        if np.lib.NumpyVersion(scipy_version) < "1.11.4":
            raise ValueError("Geometry LP requires SciPy >= 1.11.4 for native threads forwarding")
        matrix = sparse.csc_matrix((self.values, (self.rows, self.columns)),
                                   shape=(len(self.upper), len(self.cost)))
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise _Expired
        # SciPy >= 1.11.4 forwards the native HiGHS threads option with this warning.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected:.*threads.*",
                                    category=OptimizeWarning)
            diagnostics["lp_calls"] += 1
            return linprog(self.cost, A_ub=matrix, b_ub=self.upper, bounds=self.bounds,
                           method="highs-ds", options={"time_limit": remaining, "threads": 2,
                           "primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})


def _group_tree(problem, r, reach):
    tree = []
    for group in np.unique(problem.constraints[:, 3]):
        if group == 0:
            continue
        members = np.flatnonzero(problem.constraints[:, 3] == group).tolist()
        parent = {i: i for i in members}

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        pairs = []
        for offset, i in enumerate(members):
            for j in members[offset + 1:]:
                choices = []
                for axis in (0, 1):
                    for a, b in ((i, j), (j, i)):
                        if (reach[axis][a] >> b) & 1:
                            gap = abs(r[b, axis] - r[a, axis] - r[a, axis + 2])
                            tangent = 1 - axis
                            excess = max(0.0, r[a, tangent] - r[b, tangent] - r[b, tangent + 2],
                                         r[b, tangent] - r[a, tangent] - r[a, tangent + 2])
                            choices.append((gap + excess, axis, a, b))
                pairs.append(min(choices))
        for _, axis, a, b in sorted(pairs):
            if root(a) != root(b):
                parent[root(a)] = root(b)
                tree.append((axis, a, b))
    return tree


def _position_lp(problem, topology, reach, warm, sizes, objective, config, deadline, diagnostics):
    n = problem.block_count
    lp = _LinearProgram()
    anchored = problem.constraints[:, 1] != 0
    for axis in (0, 1):
        for i in range(n):
            fixed = float(problem.target_positions[i, axis])
            lp.variable(bounds=(fixed, fixed) if anchored[i] else (0.0, None))
    left, right, bottom, top = [lp.variable() for _ in range(4)]
    template = warm.copy()
    template[:, 2:] = sizes
    extent = (template[:, :2] + sizes).max(axis=0) - template[:, :2].min(axis=0)
    for lo, hi, derivative in ((left, right, extent[1]), (bottom, top, extent[0])):
        coefficient = .5 * derivative / objective.area_reference
        lp.cost[lo] -= coefficient
        lp.cost[hi] += coefficient
    for i in range(n):
        for axis, lo, hi in ((0, left, right), (1, bottom, top)):
            k = i + axis * n
            lp.row({lo: 1, k: -1}, 0)
            lp.row({k: 1, hi: -1}, -sizes[i, axis])
            delta = lp.variable(config.movement_weight / objective.scale)
            lp.row({k: 1, delta: -1}, warm[i, axis])
            lp.row({k: -1, delta: -1}, -warm[i, axis])
    for axis, edges in enumerate((topology.x_edges, topology.y_edges)):
        for i, j in edges:
            lp.row({i + axis * n: 1, j + axis * n: -1}, -sizes[i, axis])
    for first, second, weight in problem.b2b_connectivity:
        i, j = int(first), int(second)
        if i == j or weight == 0:
            continue
        for axis in (0, 1):
            delta = lp.variable(.5 * weight / objective.wire_reference)
            constant = (sizes[j, axis] - sizes[i, axis]) / 2
            lp.row({i + axis * n: 1, j + axis * n: -1, delta: -1}, constant)
            lp.row({i + axis * n: -1, j + axis * n: 1, delta: -1}, -constant)
    for pin_id, block_id, weight in problem.p2b_connectivity:
        i, p = int(block_id), int(pin_id)
        if weight == 0:
            continue
        for axis in (0, 1):
            delta = lp.variable(.5 * weight / objective.wire_reference)
            constant = problem.pins_pos[p, axis] - sizes[i, axis] / 2
            lp.row({i + axis * n: 1, delta: -1}, constant)
            lp.row({i + axis * n: -1, delta: -1}, -constant)
    gap_cost = config.gap_weight / objective.scale
    for i, code in enumerate(problem.constraints[:, 4]):
        if code == 0:
            continue
        slack = lp.variable(gap_cost)
        options = ((1, {i: 1, left: -1, slack: -1}, 0),
                   (2, {right: 1, i: -1, slack: -1}, sizes[i, 0]),
                   (4, {top: 1, i + n: -1, slack: -1}, sizes[i, 1]),
                   (8, {i + n: 1, bottom: -1, slack: -1}, 0))
        for bit, terms, bound in options:
            if code & bit:
                lp.row(terms, bound)
    for axis, a, b in _group_tree(problem, template, reach):
        gap = lp.variable(gap_cost)
        lp.row({b + axis * n: 1, a + axis * n: -1, gap: -1}, sizes[a, axis])
        tangent = 1 - axis
        margin = config.contact_fraction * min(sizes[a, tangent], sizes[b, tangent])
        for i, j in ((a, b), (b, a)):
            excess = lp.variable(gap_cost)
            lp.row({i + tangent * n: 1, j + tangent * n: -1, excess: -1},
                   sizes[j, tangent] - margin)
    return lp.solve(deadline, diagnostics)


def _shape_units(problem):
    rigid = (problem.constraints[:, :2] != 0).any(axis=1)
    used, units = set(), []
    for group in np.unique(problem.constraints[:, 2]):
        if group == 0:
            continue
        members = np.flatnonzero(problem.constraints[:, 2] == group)
        if len(members) > 1 and not rigid[members].any() and np.all(problem.area_targets[members] == problem.area_targets[members[0]]):
            units.append(tuple(map(int, members)))
            used.update(members.tolist())
    units.extend((int(i),) for i in np.flatnonzero(~rigid) if i not in used)
    return sorted(units, key=lambda ids: (-len(ids), -float(problem.area_targets[list(ids)].sum()), ids))


def optimize_geometry(problem: ProblemInput, topology, warm_start, max_seconds: float,
                      seed: int = 0, *, config: GeometryConfig | None = None) -> GeometryResult:
    """Solve a candidate topology, returning no layout on error or timeout.

    A changed topology need not be satisfied by warm_start, but warm_start must
    be hard-legal for the original problem. No caller arrays are modified.
    """
    started = time.perf_counter()
    diagnostics = {"lp_calls": 0, "shape_trials": 0, "rejected_candidates": 0,
                   "solver": "scipy/highs-ds", "threads": 2}
    objective = None
    budget_value = None

    def finish(status, layout=None, cost=None, soft=None, reason=""):
        diagnostics["reason"] = reason
        elapsed = time.perf_counter() - started
        diagnostics["budget_seconds"] = budget_value
        diagnostics["budget_overrun_seconds"] = None if budget_value is None else max(0.0, elapsed - budget_value)
        return GeometryResult(status, None if layout is None else layout.copy(), elapsed, cost,
                              None if objective is None else objective.objective_id, soft, diagnostics)

    try:
        if isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float, np.integer, np.floating)):
            raise ValueError("max_seconds must be finite and nonnegative")
        if not math.isfinite(max_seconds) or max_seconds < 0:
            raise ValueError("max_seconds must be finite and nonnegative")
        budget_value = float(max_seconds)
        if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        diagnostics["seed"] = int(seed)
        if max_seconds == 0:
            return finish("timeout", reason="zero_budget")
        deadline = started + max_seconds
        config = GeometryConfig() if config is None else config
        if not isinstance(config, GeometryConfig) or not isinstance(problem, ProblemInput):
            raise ValueError("Expected ProblemInput and GeometryConfig")
        warm = array_copy(warm_start)
        if not check_layout(problem, warm).is_feasible:
            raise ValueError("warm_start must be hard-legal for the input problem")
        topology = extract_topology(warm) if topology is None else topology
        topology, reach = validate_topology(topology, problem.block_count)
        objective = InputObjective(problem)
        if time.perf_counter() >= deadline:
            raise _Expired
        if problem.block_count == 0:
            cost, soft, stats = objective.measure(warm)
            diagnostics["final_metrics"] = stats
            if time.perf_counter() >= deadline:
                raise _Expired
            return finish("ok", warm, cost, soft, "empty_instance")
        rigid = (problem.constraints[:, :2] != 0).any(axis=1)
        anchored = problem.constraints[:, 1] != 0
        warm[rigid, 2:] = problem.target_positions[rigid, 2:]
        warm[anchored] = problem.target_positions[anchored]
        best, best_cost, best_soft = None, math.inf, None

        def consider(candidate):
            nonlocal best, best_cost, best_soft
            checked = check_layout(problem, candidate, topology)
            if not checked.is_feasible:
                diagnostics["rejected_candidates"] += 1
                diagnostics["last_rejection"] = checked.reason
                return
            cost, soft, stats = objective.measure(candidate)
            if not math.isfinite(cost):
                raise ValueError("Nonfinite objective")
            if cost < best_cost - 1e-12:
                best, best_cost, best_soft = candidate.copy(), cost, soft
                diagnostics["final_metrics"] = stats

        if check_layout(problem, warm, topology).is_feasible:
            consider(warm)

        def attempt(sizes):
            if time.perf_counter() >= deadline:
                raise _Expired
            result = _position_lp(problem, topology, reach, warm, sizes, objective, config, deadline, diagnostics)
            diagnostics["last_solver_status"] = int(result.status)
            if result.status == 1 or time.perf_counter() >= deadline:
                raise _Expired
            if result.status == 2:
                return
            if not result.success or result.x is None or not np.isfinite(result.x).all():
                raise RuntimeError(f"LP failed: {result.message}")
            candidate = np.c_[np.maximum(0.0, result.x[:2 * problem.block_count].reshape(2, -1).T), sizes]
            candidate[rigid, 2:] = problem.target_positions[rigid, 2:]
            candidate[anchored] = problem.target_positions[anchored]
            consider(candidate)

        attempt(warm[:, 2:].copy())
        seen = {warm[:, 2:].tobytes()}
        for unit in _shape_units(problem):
            if diagnostics["shape_trials"] >= config.max_shape_trials:
                break
            base = (best if best is not None else warm).copy()
            ids = list(unit)
            roots = np.sqrt(problem.area_targets[ids])
            center = float(np.log(base[ids, 2] / roots).mean())
            for value in (center, center - config.z_step, center + config.z_step):
                if diagnostics["shape_trials"] >= config.max_shape_trials:
                    break
                sizes = base[:, 2:].copy()
                z = float(np.clip(value, -config.max_abs_z, config.max_abs_z))
                sizes[ids, 0] = roots * math.exp(z)
                sizes[ids, 1] = problem.area_targets[ids] / sizes[ids, 0]
                key = sizes.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                diagnostics["shape_trials"] += 1
                attempt(sizes)
        if time.perf_counter() >= deadline:
            raise _Expired
        if best is None:
            diagnostics["infeasibility_scope"] = "tested_shape_assignments_only"
            return finish("infeasible", reason="no_feasible_candidate")
        return finish("ok", best, best_cost, best_soft, "best_checked_candidate")
    except _Expired:
        return finish("timeout", reason="time_limit")
    except (ValueError, TypeError, RuntimeError) as exc:
        diagnostics["error"] = str(exc)
        return finish("error", reason=type(exc).__name__)
