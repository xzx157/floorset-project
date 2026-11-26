"""Compare two equal-work shortlists and measure the fixed cache's headroom."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from project.scripts.experiment_store import save_json, sha256
from ..v020_reference_graph_ppo.runtime import load_reference_model, official_metrics, score_total
from ..v055_topology_a_q.audit import outcomes
from ..v055_topology_a_q.cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, SCALES, LegalizedCases
from ..v061_uncapped_topology.search import GeometryPool
from .search import BUDGET, SEARCH_SEED, make_menu


ROOT = -1
DEPLOY = ("direct", "raw3", "soft3")
ORACLES = ("oracle_raw3", "oracle_soft3", "oracle_union", "selectable_union")
FULL_ORACLES = ("oracle_cache", "selectable_cache")
WORK = ("a_calls", "qp_calls", "shape_modes", "geometry_fallbacks",
        "geometry_seconds", "topology_seconds", "selection_seconds", "solve_seconds")


def compare_case(item, reference, index, audit_full):
    case = item.case
    menu = make_menu(case.problem, item.layout, reference)
    geometry = GeometryPool(case.problem, item.neural)
    root = geometry.evaluate(item.layout)
    points = {ROOT: root}
    inputs = {ROOT: item.layout_sha256}
    choices = {"raw3": menu.raw, "soft3": menu.diversified}
    order = ("raw3", "soft3") if index % 2 == 0 else ("soft3", "raw3")
    values = {}

    def evaluate(i):
        if i not in points:
            raw = menu.candidates[i].raw
            points[i] = geometry.evaluate(raw)
            inputs[i] = hashlib.sha256(raw.tobytes()).hexdigest()
        return points[i]

    def score(i):
        if i not in values:
            point = points[i]
            value = official_metrics(case, point.layout)
            if not value.is_feasible or not np.isfinite(value.cost) or point.work["shape_modes"] != 8:
                raise ValueError(f"invalid or incomplete A endpoint for {case.group}, rank {i + 1}")
            values[i] = {
                "rank": i + 1, "input_sha256": inputs[i], "cost": float(value.cost),
                "hpwl_gap": float(value.hpwl_gap), "area_gap": float(value.area_gap),
                "violations_relative": float(value.violations_relative),
                "selectable": i == ROOT or geometry.guarded_choice(root, (point,), menu.objective)[0] is point,
                "geometry": point.work,
            }
        return values[i]

    def record(winner, ranks, search_seconds, selection_seconds):
        work = [points[i].work for i in (ROOT, *ranks)]
        a_seconds = geometry.setup_seconds + sum(row["seconds"] for row in work)
        return {
            "rank": winner + 1, "ranks": [i + 1 for i in ranks], "a_calls": len(work),
            "qp_calls": sum(row["qp_calls"] for row in work),
            "shape_modes": sum(row["shape_modes"] for row in work),
            "geometry_fallbacks": sum(row["fallback"] for row in work),
            "geometry_seconds": a_seconds, "topology_seconds": search_seconds,
            "selection_seconds": selection_seconds,
            "solve_seconds": item.seconds + search_seconds + a_seconds + selection_seconds,
        }

    methods = {"direct": record(ROOT, (), 0., 0.)}
    winners = {"direct": ROOT}
    selection = {"raw3": menu.raw_select_seconds, "soft3": menu.diversified_select_seconds}
    for name in order:
        ranks = choices[name]
        endpoints = tuple(evaluate(i) for i in ranks)
        began = time.perf_counter()
        winner, _ = geometry.guarded_choice(root, endpoints, menu.objective)
        elapsed = time.perf_counter() - began
        winners[name] = next((i for i in ranks if points[i] is winner), ROOT)
        methods[name] = record(winners[name], ranks, menu.search["seconds"], selection[name] + elapsed)
    paired_a_calls = len(points)
    union = tuple(dict.fromkeys((*menu.raw, *menu.diversified)))

    def oracle(ranks, selectable_only=False):
        eligible = (i for i in (ROOT, *ranks) if not selectable_only or score(i)["selectable"])
        return min(eligible, key=lambda i: score(i)["cost"])

    winners.update(oracle_raw3=oracle(menu.raw), oracle_soft3=oracle(menu.diversified),
                   oracle_union=oracle(union), selectable_union=oracle(union, True))
    if audit_full:
        remaining = [i for i in range(len(menu.candidates)) if i not in points]
        print(f"  full cache {case.blocks} blocks, {len(menu.candidates)} candidates, "
              f"{len(remaining)} additional A", flush=True)
        for count, i in enumerate(remaining, start=1):
            evaluate(i)
            if count % 16 == 0 or count == len(remaining):
                print(f"    {case.blocks} blocks, full-cache additional A {count}/{len(remaining)}", flush=True)
        all_candidates = tuple(range(len(menu.candidates)))
        winners["oracle_cache"] = oracle(all_candidates)
        winners["selectable_cache"] = oracle(all_candidates, True)
    scores = {name: score(winner)["cost"] for name, winner in winners.items()}
    return {
        "group": case.group, "blocks": case.blocks, "case_index": index,
        "legalizer_sha256": item.layout_sha256, "legalize_seconds": item.seconds,
        "search": menu.search, "pool_size": len(menu.candidates), "full_cache": audit_full,
        "nominations": [i + 1 for i in menu.nominations], "different_shortlists": set(menu.raw) != set(menu.diversified),
        "paired_a_calls": paired_a_calls, "unique_a_calls": len(points),
        "methods": methods, "winner_ranks": {name: i + 1 for name, i in winners.items()},
        "candidates": [score(i) for i in sorted(points)], **scores,
    }


def summarize(rows, methods, baseline):
    reference = score_total(rows, baseline)
    base = np.asarray([row[baseline] for row in rows])
    summary = {}
    for name in methods:
        costs = np.asarray([row[name] for row in rows])
        weighted = score_total(rows, name)
        work = (
            {field: sum(row["methods"][name][field] for row in rows) for field in WORK}
            if name in DEPLOY else {}
        )
        summary[name] = {
            "weighted": weighted, "mean": float(costs.mean()),
            "relative_cost_percent": 100. * (weighted / reference - 1.),
            "wins_ties_losses": outcomes(costs - base), **work,
        }
    return summary


def relative_interval(rows, seed):
    sizes = np.asarray([row["blocks"] for row in rows])
    groups = [np.flatnonzero(sizes == size) for size in np.unique(sizes)]
    rng = np.random.default_rng(seed)
    draw = np.concatenate([rng.choice(group, (20000, len(group))) for group in groups], axis=1)
    weights = np.exp((sizes[draw[0]] - sizes.max()) / 12.)
    raw = np.asarray([row["raw3"] for row in rows])
    soft = np.asarray([row["soft3"] for row in rows])
    return np.quantile(100. * ((soft[draw] @ weights) / (raw[draw] @ weights) - 1.), [.025, .975]).tolist()


def checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    save_json(temporary, value)
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--oracle-per-scale", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026112664)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if (args.per_scale < 1 or not 0 <= args.oracle_per_scale <= args.per_scale
            or len(set(args.scales)) != len(args.scales) or output.exists() or not output.is_relative_to(PROJECT)):
        parser.error("choose unique scales, valid counts and a new summary inside project/")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cases = LegalizedCases(args.data, "validation", args.scales, args.per_scale, args.seed)
    selected = [(cases.data.records[shard], index) for shard, index in cases.selected]
    rng = np.random.default_rng(args.seed + 1)
    oracle_indices = set()
    for scale in sorted(args.scales):
        positions = [i for i, (record, _) in enumerate(selected) if record["blocks"] == scale]
        oracle_indices.update(rng.choice(positions, args.oracle_per_scale, replace=False).tolist())
    case_groups = [f"{record['sha256'][:16]}:{index}" for record, index in selected]
    here = Path(__file__).resolve().parent
    files = (Path(__file__).resolve(), here / "search.py",
             here.parent / "v055_topology_a_q/search.py", here.parent / "v061_uncapped_topology/search.py",
             PROJECT / "ml/initial_placement/experiments/versions/v046_uncapped_geometry/geometry.py")
    config = {
        "source": cases.source, "sources_sha256": {p.relative_to(PROJECT).as_posix(): sha256(p) for p in files},
        "reference_sha256": sha256(args.reference), "seed": args.seed, "scales": list(args.scales),
        "per_scale": args.per_scale, "oracle_per_scale": args.oracle_per_scale,
        "groups": case_groups, "full_cache_indices": sorted(oracle_indices),
        "budget": {"search_seed": SEARCH_SEED, "expansions": BUDGET.expansions,
                   "fast_per_expansion": BUDGET.candidates_per_expansion,
                   "trials_per_expansion": BUDGET.trials_per_expansion, "finalists": BUDGET.finalists,
                   "wall_clock_limit": False},
    }
    partial = output.parent / "partial"
    partial.mkdir(parents=True, exist_ok=True)
    config_path = partial / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("saved case checkpoints use a different experiment configuration")
    else:
        checkpoint(config_path, config)
    rows = {}
    jobs = []
    for index, group in enumerate(case_groups):
        path = partial / f"{index:04d}.json"
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["group"] != group or row["full_cache"] != (index in oracle_indices):
                raise ValueError("saved case checkpoint has a different group or candidate budget")
            rows[index] = row
        else:
            jobs.append((index, cases.selected[index], path))
    print(f"{len(case_groups)} paired cases, {len(oracle_indices)} full caches, {len(rows)} completed", flush=True)
    cases.selected = [member for _, member, _ in jobs]
    reference = load_reference_model(args.reference)
    for (index, _, path), item in zip(jobs, cases, strict=True):
        row = compare_case(item, reference, index, index in oracle_indices)
        if row["group"] != case_groups[index]:
            raise ValueError("sample order changed")
        checkpoint(path, row)
        rows[index] = row
        print(f"{len(rows):3d}/{len(case_groups)}  {row['blocks']:3d} blocks  pool={row['pool_size']:3d}  "
              f"A={row['unique_a_calls']:3d}  raw3={row['raw3']:.6f}  soft3={row['soft3']:.6f}", flush=True)
    rows = [rows[i] for i in range(len(case_groups))]
    full = [row for row in rows if row["full_cache"]]
    if any(row["methods"]["raw3"]["a_calls"] != row["methods"]["soft3"]["a_calls"] for row in rows):
        raise ValueError("paired shortlist work counts differ")
    report = {
        "config": config, "initialization_seconds": cases.initialization_seconds,
        "cases": len(rows), "full_cache_cases": len(full),
        "encoding_failures": sum(row["search"]["encoding_error"] is not None for row in rows),
        "different_shortlists": sum(row["different_shortlists"] for row in rows),
        "search_fast_scores": sum(row["search"]["fast_scores"] for row in rows),
        "paired_a_calls": sum(row["paired_a_calls"] for row in rows),
        "unique_a_calls": sum(row["unique_a_calls"] for row in rows),
        "summary": summarize(rows, (*DEPLOY, *ORACLES), "raw3"),
        "soft3_relative_ci95_percent": relative_interval(rows, args.seed),
        "full_cache_summary": summarize(full, (*DEPLOY, *ORACLES, *FULL_ORACLES), "raw3") if full else {},
        "rows": rows,
    }
    checkpoint(output, report)
    print(json.dumps(report["summary"]), flush=True)
    print(json.dumps(report["full_cache_summary"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
