"""Check whether a wider raw and soft-constraint shortlist improves full A."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from project.ml.layout_refinement.geometry import check_layout
from project.scripts.experiment_store import save_json, sha256
from ..v003_topology_ppo.ecbl import Incompatible
from ..v013_calibrated_quality.environment import CalibratedEnvironment
from ..v013_calibrated_quality.objective import CalibratedObjective
from ..v018_graph_ppo.rollout import graph_rollout
from ..v020_reference_graph_ppo.runtime import load_reference_model, official_metrics, score_total
from ..v055_topology_a_q.audit import outcomes
from ..v055_topology_a_q.cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, LegalizedCases
from ..v061_uncapped_topology.search import GeometryPool, RawBeam, signature


METHODS = ("direct", "guard5", "oracle5", "guard16", "oracle16")


def finalists(env, layout):
    remaining = sorted(env.cache.values(), key=lambda node: (node.raw_cost, node.depth))
    seen = {signature(layout), signature(env.root.raw)}
    selected = []

    def add(nodes, limit):
        count = 0
        for node in nodes:
            key = signature(node.raw)
            if key in seen or not check_layout(env.problem, node.raw).is_feasible:
                continue
            seen.add(key)
            selected.append(node)
            count += 1
            if count == limit:
                return

    add(remaining, 12)
    for index in (9, 10):
        remaining.sort(key=lambda node: (node.snapshot.features[index], node.raw_cost, node.depth))
        add(remaining, 2)
    return [node.raw for node in selected]


def compare(item, reference, seed):
    case = item.case
    started = time.perf_counter()
    objective = CalibratedObjective(case.problem, reference)
    failure = None
    layouts = []
    fast_scores = 0
    try:
        env = CalibratedEnvironment(case.problem, item.layout, 2., None, objective=objective)
    except (Incompatible, ValueError) as error:
        failure = str(error)
    else:
        _, graph = graph_rollout(env, RawBeam(), 1024, np.random.default_rng(seed),
                                stochastic=False, proposal_seed=seed)
        layouts = finalists(env, item.layout)
        fast_scores = graph["fast_scores"]
    search_seconds = time.perf_counter() - started
    pool = GeometryPool(case.problem, item.neural)
    root = pool.evaluate(item.layout)
    candidates = [pool.evaluate(layout) for layout in layouts]
    values = {}
    for point in (root, *candidates):
        scored = official_metrics(case, point.layout)
        if not scored.is_feasible or not np.isfinite(scored.cost):
            raise ValueError(f"invalid wide shortlist endpoint for {case.group}")
        values[id(point)] = float(scored.cost)
    row = {"group": case.group, "blocks": case.blocks, "legalizer_sha256": item.layout_sha256,
           "fast_scores": fast_scores, "encoding_error": failure, "direct": values[id(root)],
           "cost_by_finalist": [values[id(p)] for p in candidates], "methods": {}}

    def record(name, point, pool_points, topology):
        row[name] = values[id(point)]
        row["methods"][name] = {
            "solve_seconds": item.seconds + topology + pool.setup_seconds
            + sum(p.work["seconds"] for p in pool_points),
            "a_calls": len(pool_points), "changed": point is not root,
        }

    record("direct", root, [root], 0.)
    for limit in (5, 16):
        options = candidates[:limit]
        evaluated = [root, *options]
        guarded, _ = pool.guarded_choice(root, options, objective)
        oracle = min(evaluated, key=lambda point: values[id(point)])
        record(f"guard{limit}", guarded, evaluated, search_seconds)
        record(f"oracle{limit}", oracle, evaluated, search_seconds)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("use a new output inside project/")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    first = json.loads(args.primary.read_text(encoding="utf-8"))
    cases = LegalizedCases(args.data, "validation", first["scales"], first["per_scale"], first["seed"])
    ref_hash = sha256(args.reference)
    if cases.source != first["source"] or first["reference_sha256"] != ref_hash:
        raise ValueError("different source or reference proxy for wider shortlist comparison")
    selected = [(index, member) for index, member in enumerate(cases.selected)
                if cases.data.records[member[0]]["blocks"] >= 110]
    cases.selected = [member for _, member in selected]
    reference = load_reference_model(args.reference)
    rows = []
    for (index, _), item in zip(selected, cases):
        row = compare(item, reference, first["seed"] + index)
        previous = first["rows"][index]
        if previous["group"] != row["group"]:
            raise ValueError("wider shortlist case order changed")
        row["same_legalizer_as_primary"] = previous["legalizer_sha256"] == row["legalizer_sha256"]
        rows.append(row)
        print(f"{len(rows)}/{len(selected)}  {row['blocks']:3d} blocks  "
              f"{len(row['cost_by_finalist'])} finalists  A={row['direct']:.6f} "
              f"oracle5={row['oracle5']:.6f} oracle16={row['oracle16']:.6f}", flush=True)
    if not rows:
        raise ValueError("primary report requires cases with at least 110 blocks")
    costs = {"direct": score_total(rows, "direct")}
    summary = {}
    for name in METHODS:
        weighted = score_total(rows, name)
        summary[name] = {
            "weighted": weighted, "relative_cost_percent": 100. * (weighted / costs["direct"] - 1.),
            "wins_ties_losses": outcomes(np.asarray([row[name] - row["direct"] for row in rows])),
            "solve_seconds": sum(row["methods"][name]["solve_seconds"] for row in rows),
            "a_calls": sum(row["methods"][name]["a_calls"] for row in rows),
        }
    report = {
        "primary_sha256": sha256(args.primary), "source": cases.source, "reference_sha256": ref_hash,
        "cases": len(rows), "same_legalizer_as_primary": sum(row["same_legalizer_as_primary"] for row in rows),
        "summary": summary, "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
