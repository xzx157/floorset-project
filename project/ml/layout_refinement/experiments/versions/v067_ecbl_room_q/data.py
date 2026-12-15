"""Replay only audited internal v159 starts. Perturbations are training-only."""

import json
from pathlib import Path

import numpy as np

from ..v048_operator_q.cases import DATA_ROOT, SCALES
from ..v053_topology_a_ranker.collection import build_case, selected_cases
from project.ml.layout_refinement.geometry import check_layout


def iter_starts(folder, split):
    folder = Path(folder)
    report = json.loads((folder / "starts.json").read_text(encoding="utf-8"))
    if split not in ("training", "validation") or report["split"] != split:
        raise ValueError("unexpected internal split")
    data, selected = selected_cases(DATA_ROOT, split, SCALES, report["per_scale"], report["seed"])
    if report["split_audit"] != data.split_audit_sha256 or len(report["rows"]) != len(selected):
        raise ValueError("split audit or sample count changed")
    for row, (shard, index) in zip(report["rows"], selected):
        case, _ = build_case(data, shard, index)
        if (case.group, shard, index) != (row["group"], row["shard"], row["index"]):
            raise ValueError("unexpected case identity")
        x = np.load(folder / f"{shard}_{index}.npy", allow_pickle=False)
        if not check_layout(case.problem, x).is_feasible or not np.all(x[:, :2] >= 0.):
            raise ValueError("invalid start")
        yield case, x, row


def perturb(problem, x, rng, count):
    """Vacate a constrained room, parking its occupant on a new outer strip."""
    flags = problem.constraints
    possible = np.flatnonzero((flags[:, 1] == 0) & (flags[:, 3:] > 0).any(axis=1))
    high = (x[:, :2] + x[:, 2:]).max(axis=0)
    for i in rng.permutation(possible)[:count]:
        u = int(rng.integers(2))
        v = 1 - u
        changed = x.copy()
        changed[i, u] = high[u] + rng.uniform(.01, .25) * x[i, u + 2]
        changed[i, v] = rng.uniform(0., max(0., high[v] - x[i, v + 2]))
        yield changed
