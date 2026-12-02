"""Collect full-A-matched contact trajectories from audited internal cases."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from project.scripts.experiment_store import save_json, sha256
from ..v020_reference_graph_ppo.runtime import load_reference_model, official_metrics, score_total
from ..v048_operator_q.moves import warmup
from ..v055_topology_a_q.audit import outcomes
from ..v055_topology_a_q.cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, LegalizedCases
from ..v058_measured_geometry_budget.search import full_a
from .search import FAMILIES, FEATURES, MENU_FRACTION, TRIALS_PER_FAMILY, ContactEnvironment, layout_key


SCALES = tuple(np.linspace(21, 120, 24).round().astype(int).tolist())
METHODS = ("direct", "menu_stop", "greedy_one", "greedy_two", "oracle_one", "oracle_two")


def _metrics(case, layout):
    checked = official_metrics(case, layout)
    if not checked.is_feasible or not np.isfinite(checked.cost):
        raise ValueError(f"invalid endpoint for internal case {case.group}")
    return float(checked.cost), float(checked.hpwl_gap), float(checked.area_gap), float(checked.violations_relative)


def _greedy(state, menu):
    choices = [family for family, candidate in menu.choices.items() if candidate.energy < state.energy - 1e-10]
    return min(choices, key=lambda name: (menu.choices[name].energy, name), default=None)


def _has_targets(environment, state):
    geometry = environment.geometry
    boundary = state.metrics.boundary_misses & geometry.movable
    components = state.metrics.components
    grouping = (geometry.group_links & (components[:, None] != components)).any(axis=1) & geometry.movable
    return bool((boundary | grouping).any())


def collect_case(item, reference, index):
    case = item.case
    direct_layout, direct_work = full_a(case.problem, item.layout, item.neural)
    total = direct_work["refine_seconds"]
    fraction = direct_work["qp_seconds"] / total
    environment = ContactEnvironment(case.problem, reference, item.layout)
    root = environment.root
    order = FAMILIES if index % 2 == 0 else FAMILIES[::-1]
    menu = environment.menu(root, max(0., total * MENU_FRACTION - environment.setup_seconds), order)
    charged = environment.setup_seconds + menu.seconds
    terminals = {
        "direct": {
            "cost": _metrics(case, direct_layout),
            "work": {"seconds": total, "menu_seconds": 0., "a_calls": 1, "overrun_seconds": 0.},
            "input_key": layout_key(item.layout),
        },
    }

    def label(path, state, spent, features=None):
        layout, work = environment.finish(state, item.neural, total, fraction, spent)
        terminals[path] = {
            "cost": _metrics(case, layout), "work": work, "input_key": layout_key(state.layout),
        }
        if features is not None:
            terminals[path]["features"] = features.tolist()

    label("stop", root, charged)
    frontiers = {"root": {"choices": list(menu.choices), "seconds": charged,
                         "trials": menu.trials, "targets": menu.targets}}
    one_choice = _greedy(root, menu) or "stop"
    two_choice = one_choice
    depth_two = []
    known = {terminals["stop"]["input_key"], *(layout_key(state.layout) for state in menu.choices.values())}
    for family, state in menu.choices.items():
        label(family, state, charged, environment.features(root, state, family, 0))
        if not _has_targets(environment, state):
            continue
        second = environment.menu(state, total * MENU_FRACTION, order)
        spent = charged + second.seconds
        frontiers[family] = {"choices": list(second.choices), "seconds": second.seconds,
                             "trials": second.trials, "targets": second.targets}
        label(f"{family}/stop", state, spent)
        if family == one_choice:
            two_choice = f"{family}/{_greedy(state, second) or 'stop'}"
        for action, candidate in second.choices.items():
            path = f"{family}/{action}"
            label(path, candidate, spent, environment.features(state, candidate, action, 1))
            fingerprint = terminals[path]["input_key"]
            if fingerprint not in known:
                depth_two.append(path)
                known.add(fingerprint)

    def best(paths):
        return min(paths, key=lambda path: terminals[path]["cost"][0])

    first = ("stop", *menu.choices)
    chosen = {
        "direct": "direct", "menu_stop": "stop", "greedy_one": one_choice, "greedy_two": two_choice,
        "oracle_one": best(first), "oracle_two": best((*first, *depth_two)),
    }
    return {
        "group": case.group, "blocks": case.blocks, "start_sha256": item.layout_sha256,
        "legalize_seconds": item.seconds, "budget_seconds": total, "polish_fraction": fraction,
        "frontiers": frontiers, "depth_two_unique": depth_two, "terminals": terminals, "chosen": chosen,
        **{method: terminals[path]["cost"][0] for method, path in chosen.items()},
    }


def summarize(rows, seed):
    sizes = np.array([row["blocks"] for row in rows])
    strata = [np.flatnonzero(sizes == size) for size in np.unique(sizes)]
    rng = np.random.default_rng(seed)
    samples = np.concatenate([rng.choice(indices, size=(10000, len(indices))) for indices in strata], axis=1)
    weights = np.exp((sizes[samples[0]] - sizes.max()) / 12.)
    costs = {method: np.asarray([row[method] for row in rows]) for method in METHODS}
    resampled = {method: values[samples] @ weights for method, values in costs.items()}
    comparisons = {}
    for method in METHODS:
        work = [row["terminals"][row["chosen"][method]]["work"] for row in rows]
        comparisons[method] = {
            "weighted": score_total(rows, method),
            "wins_ties_losses_vs_direct": outcomes(costs[method] - costs["direct"]),
            "relative_cost_ci95_vs_direct_percent": np.quantile(
                100. * (resampled[method] / resampled["direct"] - 1.), [.025, .975],
            ).tolist(),
            "seconds": sum(item["seconds"] for item in work),
            "menu_seconds": sum(item["menu_seconds"] for item in work),
            "overrun_cases": sum(item["overrun_seconds"] > 0. for item in work),
            "overrun_seconds": sum(item["overrun_seconds"] for item in work),
            "max_overrun_seconds": max(item["overrun_seconds"] for item in work),
        }

    def improvement(method, baseline):
        delta = costs[method] - costs[baseline]
        return {
            "wins_ties_losses": outcomes(delta),
            "reduction_percent": 100. * (1. - score_total(rows, method) / score_total(rows, baseline)),
            "reduction_ci95_percent": np.quantile(
                100. * (1. - resampled[method] / resampled[baseline]), [.025, .975],
            ).tolist(),
        }

    return {
        "cases": len(rows), "legalize_seconds": sum(row["legalize_seconds"] for row in rows),
        "shared_budget_seconds": sum(row["budget_seconds"] for row in rows),
        "initial_targets": {
            family: sum(row["frontiers"]["root"]["targets"].get(family, 0) > 0 for row in rows)
            for family in FAMILIES
        },
        "initial_candidates": {
            family: sum(family in row["frontiers"]["root"]["choices"] for row in rows)
            for family in FAMILIES
        },
        "cases_with_initial_candidates": sum(bool(row["frontiers"]["root"]["choices"]) for row in rows),
        "cases_with_distinct_second_step": sum(bool(row["depth_two_unique"]) for row in rows),
        "labeled_a_calls": sum(v["work"]["a_calls"] for row in rows for v in row["terminals"].values()),
        "comparisons": comparisons,
        "oracle_one_vs_greedy_one": improvement("oracle_one", "greedy_one"),
        "oracle_two_vs_greedy_two": improvement("oracle_two", "greedy_two"),
        "oracle_two_vs_oracle_one": improvement("oracle_two", "oracle_one"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), required=True)
    parser.add_argument("--per-scale", type=int, required=True)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    run, output = args.replay.resolve(), args.output.resolve()
    if (args.per_scale < 1 or len(set(args.scales)) != len(args.scales) or output.exists()
            or not run.is_relative_to(PROJECT) or not output.is_relative_to(PROJECT)):
        parser.error("use unique scales, positive counts and project output paths")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    warmup()
    cases = LegalizedCases(args.data, args.split, args.scales, args.per_scale, args.seed)
    group_order = [f"{cases.data.records[shard]['sha256'][:16]}:{index}" for shard, index in cases.selected]
    config = {
        "source": cases.source, "reference_sha256": sha256(args.reference),
        "scales": list(args.scales), "per_scale": args.per_scale, "seed": args.seed,
        "menu_fraction": MENU_FRACTION, "trials_per_family": TRIALS_PER_FAMILY,
        "features": list(FEATURES), "groups": group_order,
        "code_sha256": {name: sha256(Path(__file__).with_name(name)) for name in ("collect.py", "search.py")},
    }
    run.mkdir(parents=True, exist_ok=True)
    metadata, replay = run / "config.json", run / "replay.jsonl"
    rows = []
    if metadata.exists():
        if json.loads(metadata.read_text(encoding="utf-8")) != config:
            raise ValueError("replay configuration changed")
        if replay.exists():
            with replay.open("r", encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
        if [row["group"] for row in rows] != group_order[:len(rows)]:
            raise ValueError("replay case order changed")
    else:
        if replay.exists():
            raise ValueError("replay requires its original configuration")
        save_json(metadata, config)
    cases.selected = cases.selected[len(rows):]
    reference = load_reference_model(args.reference)
    started = time.perf_counter()
    with replay.open("a", encoding="utf-8") as stream:
        for index, item in enumerate(cases, len(rows)):
            row = collect_case(item, reference, index)
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
            rows.append(row)
            print(f"{index + 1}/{len(group_order)}  {row['blocks']:3d} blocks  "
                  f"{len(row['frontiers']['root']['choices'])} first, {len(row['depth_two_unique'])} second  "
                  f"A={row['direct']:.6f} greedy={row['greedy_one']:.6f} "
                  f"oracle={row['oracle_one']:.6f}/{row['oracle_two']:.6f}", flush=True)
    result = summarize(rows, args.seed)
    report = {
        **config, **result, "replay_sha256": sha256(replay), "collection_seconds_this_run": time.perf_counter() - started,
        "rows": [
            {
                "group": row["group"], "blocks": row["blocks"], "start_sha256": row["start_sha256"],
                "budget_seconds": row["budget_seconds"], "chosen": row["chosen"],
                **{method: row[method] for method in METHODS},
            } for row in rows
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
