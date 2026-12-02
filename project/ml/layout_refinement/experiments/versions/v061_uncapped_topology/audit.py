"""Measure the marginal quality of topology edits from the same legal layout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from project.scripts.experiment_store import save_json, sha256
from ..v020_reference_graph_ppo.runtime import load_reference_model, official_metrics, score_total
from ..v055_topology_a_q.audit import outcomes
from ..v055_topology_a_q.cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, SCALES, LegalizedCases
from .search import FINALISTS, WORK_LIMITS, GeometryPool, RawBeam, search, signature


METHODS = (
    "direct", "decoded", "raw112", "guard112", "raw1024", "guard1024",
    "guard1024_top5", "oracle1024_top5",
)


def compare_case(item, reference, seed):
    case = item.case
    objective, decoded, encoding, error, beams = search(case.problem, item.layout, reference, seed)
    pool = GeometryPool(case.problem, item.neural)
    root = pool.evaluate(item.layout)
    decoded_a = root if signature(decoded) == signature(item.layout) else pool.evaluate(decoded)
    scores = {}

    def metrics(layout):
        result = official_metrics(case, layout)
        if not result.is_feasible or not np.isfinite(result.cost):
            raise ValueError(f"invalid evaluation endpoint for {case.group}")
        return [float(result.cost), float(result.hpwl_gap), float(result.area_gap),
                float(result.violations_relative)]

    def post_a(endpoint):
        if id(endpoint) not in scores:
            scores[id(endpoint)] = metrics(endpoint.layout)
        return scores[id(endpoint)]

    row = {
        "group": case.group, "blocks": case.blocks, "legalizer_sha256": item.layout_sha256,
        "legalize_seconds": item.seconds, "encoding_seconds": encoding, "encoding_error": error,
        "input_r1": metrics(item.layout), "decoded_r1": metrics(decoded), "methods": {}, "searches": {},
        "base_a": post_a(root), "decoded_same": decoded_a is root,
    }

    def record(name, choice, evaluated, topology=0., counts=None):
        unique = {id(point): point for point in evaluated}
        a_seconds = pool.setup_seconds + sum(point.work["seconds"] for point in unique.values())
        row[name] = post_a(choice)[0]
        row["methods"][name] = {
            "cost_parts": post_a(choice), "uses_changed_layout": choice is not root,
            "a_calls": len(unique), "geometry_seconds": a_seconds, "topology_seconds": topology,
            "solve_seconds": item.seconds + a_seconds + topology,
            "qp_calls": sum(point.work["qp_calls"] for point in unique.values()),
            "shape_modes": sum(point.work["shape_modes"] for point in unique.values()),
            "geometry_fallbacks": sum(point.work["fallback"] for point in unique.values()),
            "fast_scores": 0 if counts is None else counts["fast_scores"],
        }

    record("direct", root, (root,))
    record("decoded", decoded_a, (decoded_a,), encoding)
    for limit, (layouts, topology) in beams.items():
        endpoints = tuple(pool.evaluate(layout) for layout in layouts)
        best_raw = endpoints[0] if endpoints else root
        stage_seconds = encoding + topology["seconds"]
        guarded, _ = pool.guarded_choice(root, endpoints[:1], objective)
        record(f"raw{limit}", best_raw, (best_raw,), stage_seconds, topology)
        record(f"guard{limit}", guarded, (root, best_raw), stage_seconds, topology)
        guarded_all, eligible = pool.guarded_choice(root, endpoints, objective)
        if limit == WORK_LIMITS[-1]:
            evaluated = (root, *endpoints)
            record("guard1024_top5", guarded_all, evaluated, stage_seconds, topology)
            record("oracle1024_top5", min(evaluated, key=lambda point: post_a(point)[0]),
                   evaluated, stage_seconds, topology)
        row["searches"][str(limit)] = {
            **topology, "before_a_raw_first": metrics(layouts[0]) if layouts else None,
            "candidates": [
                {"input_sha256": hashlib.sha256(layout.tobytes()).hexdigest(),
                 "cost_parts": post_a(endpoint), "guard_eligible": any(endpoint is point for point in eligible),
                 "geometry": endpoint.work}
                for layout, endpoint in zip(layouts, endpoints)
            ],
        }
    row["unique_a_calls"] = len(pool.cache)
    return row


def summarize(rows, seed):
    sizes = np.asarray([row["blocks"] for row in rows])
    strata = [np.flatnonzero(sizes == size) for size in np.unique(sizes)]
    rng = np.random.default_rng(seed)
    draw = np.concatenate([rng.choice(ids, (20000, len(ids))) for ids in strata], axis=1)
    weights = np.exp((sizes[draw[0]] - sizes.max()) / 12.)
    direct = np.asarray([row["direct"] for row in rows])
    sampled_direct = direct[draw] @ weights
    base = score_total(rows, "direct")
    by_method = {}
    for name in METHODS:
        cost = np.asarray([row[name] for row in rows])
        weighted = score_total(rows, name)
        work = [row["methods"][name] for row in rows]
        changes = 100. * ((cost[draw] @ weights) / sampled_direct - 1.)
        by_method[name] = {
            "weighted": weighted, "mean": float(cost.mean()),
            "relative_cost_vs_direct_percent": 100. * (weighted / base - 1.),
            "ci95_vs_direct_percent": np.quantile(changes, [.025, .975]).tolist(),
            "wins_ties_losses": outcomes(cost - direct),
            "changed_layouts": sum(d["uses_changed_layout"] for d in work),
            **{key: sum(d[key] for d in work) for key in (
                "fast_scores", "a_calls", "topology_seconds", "geometry_seconds", "solve_seconds",
                "qp_calls", "shape_modes", "geometry_fallbacks",
            )},
        }
    return by_method


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--scales", nargs="+", type=int, default=SCALES)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026112645)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if args.per_scale < 1 or len(set(args.scales)) != len(args.scales) or output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose unique scales, a positive count and a new output inside project/")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cases = LegalizedCases(args.data, "validation", args.scales, args.per_scale, args.seed)
    reference = load_reference_model(args.reference)
    rows = []
    for index, item in enumerate(cases):
        row = compare_case(item, reference, args.seed + index)
        rows.append(row)
        print(f"{index + 1}/{len(cases.selected)}  {row['blocks']:3d} blocks  "
              f"fast={row['searches']['1024']['fast_scores']:4d}  "
              f"A={row['direct']:.6f} guard5={row['guard1024_top5']:.6f} "
              f"oracle={row['oracle1024_top5']:.6f}", flush=True)
    report = {
        "cases": len(rows), "source": cases.source, "seed": args.seed, "scales": args.scales,
        "per_scale": args.per_scale, "reference_sha256": sha256(args.reference),
        "initialization_seconds": cases.initialization_seconds,
        "search_config": {
            "fast_score_limits": WORK_LIMITS, "expanded_nodes_limit": 256, "topology_trial_limit": 16384,
            "candidate_pool": RawBeam.config.candidate_pool, "frontier_limit": RawBeam.config.frontier_limit,
            "children_per_expansion": RawBeam.config.children_per_expansion, "max_depth": RawBeam.config.max_depth,
            "large_finalists": FINALISTS,
        },
        "encoding_errors": sum(row["encoding_error"] is not None for row in rows),
        "unique_a_calls": sum(row["unique_a_calls"] for row in rows),
        "summary": summarize(rows, args.seed), "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps(report["summary"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
