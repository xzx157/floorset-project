"""Fit and test a linear full-A return ranker at an unchanged finalist count."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from project.scripts.experiment_store import sha256
from ..v013_calibrated_quality.models import Regressor
from ..v020_reference_graph_ppo.runtime import load_reference_model, official_metrics, score_total
from ..v053_topology_a_ranker.collection import FEATURE_NAMES, feature_matrix
from ..v055_topology_a_q.audit import outcomes
from ..v055_topology_a_q.cases import DATA_ROOT, REFERENCE_MODEL, SCALES, LegalizedCases
from ..v061_uncapped_topology.search import GeometryPool
from ..v064_four_step_shortlist.audit import ROOT, checkpoint
from ..v064_four_step_shortlist.search import make_menu


ROLE = "four_step_full_a_gain"
LABEL_SLOTS = 16
RIDGE = .05
KEEP_RAW = 2
METHODS = ("direct", "raw3", "soft3", "ranker3")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def group_ids(data, selected):
    return [f"{data.records[shard]['sha256'][:16]}:{index}" for shard, index in selected]


def fresh_selection(dataset, count, seed, excluded):
    pools = {size: [] for size in SCALES}
    for member, group in zip(dataset.indices, group_ids(dataset, dataset.indices)):
        size = dataset.records[member[0]]["blocks"]
        if size in pools and group not in excluded:
            pools[size].append(member)
    rng = np.random.default_rng(seed)
    selected = []
    for size, pool in pools.items():
        if len(pool) < count:
            raise ValueError(f"insufficient fresh validation layouts for {size} blocks")
        selected.extend(pool[i] for i in rng.choice(len(pool), count, replace=False))
    return sorted(selected)


def training_ranks(menu):
    fixed = tuple(dict.fromkeys((*menu.raw, *menu.diversified)))
    remaining = [rank for rank in range(len(menu.candidates)) if rank not in fixed]
    count = min(len(remaining), LABEL_SLOTS - len(fixed))
    positions = np.rint(np.linspace(0, len(remaining) - 1, count)).astype(int)
    return (*fixed, *(remaining[i] for i in positions))


def features(menu, item):
    return feature_matrix(menu.candidates, menu.objective.measure(item.layout)[0])


def endpoint_cost(case, endpoint):
    score = official_metrics(case, endpoint.layout)
    if not score.is_feasible or not np.isfinite(score.cost) or endpoint.work["shape_modes"] != 8:
        raise ValueError(f"invalid or unfinished A geometry for {case.group}")
    return float(score.cost)


def train_case(item, reference):
    case = item.case
    menu = make_menu(case.problem, item.layout, reference)
    ranks = training_ranks(menu)
    geometry = GeometryPool(case.problem, item.neural)
    root = geometry.evaluate(item.layout)
    root_cost = endpoint_cost(case, root)
    x = features(menu, item)[list(ranks)].tolist() if ranks else []
    labels = []
    for rank in ranks:
        candidate = geometry.evaluate(menu.candidates[rank].raw)
        value = endpoint_cost(case, candidate)
        selectable = geometry.guarded_choice(root, (candidate,), menu.objective)[0] is candidate
        gain = max(0., 100. * math.log(root_cost / value)) if selectable else 0.
        labels.append({"rank": rank + 1, "cost": value, "selectable": selectable, "gain_percent": gain})
    return {
        "group": case.group, "blocks": case.blocks, "legalizer_sha256": item.layout_sha256,
        "encoding_error": menu.search["encoding_error"], "root_cost": root_cost, "a_calls": len(geometry.cache),
        "features": x, "labels": labels,
    }


def validate_case(item, index, reference, model):
    case = item.case
    menu = make_menu(case.problem, item.layout, reference)
    began = time.perf_counter()
    ranked = menu.raw[:KEEP_RAW]
    if len(menu.raw) > KEEP_RAW:
        predicted = model.predict(features(menu, item))[:, 0]
        chosen = max((i for i in range(len(predicted)) if i not in ranked), key=lambda i: predicted[i])
        ranked = (*ranked, chosen)
    rank_seconds = time.perf_counter() - began
    geometry = GeometryPool(case.problem, item.neural)
    root = geometry.evaluate(item.layout)
    points = {ROOT: root}
    scores = {ROOT: endpoint_cost(case, root)}
    choices = {"raw3": menu.raw, "soft3": menu.diversified, "ranker3": ranked}
    shortlist_seconds = {
        "raw3": menu.raw_select_seconds, "soft3": menu.diversified_select_seconds,
        "ranker3": menu.diversified_select_seconds + rank_seconds,
    }

    def record(winner, ranks, topology_seconds, selection_seconds):
        used = [points[i].work for i in (ROOT, *ranks)]
        a_seconds = geometry.setup_seconds + sum(row["seconds"] for row in used)
        return {
            "rank": winner + 1, "ranks": [i + 1 for i in ranks], "a_calls": len(used),
            "shape_modes": sum(row["shape_modes"] for row in used),
            "geometry_seconds": a_seconds, "topology_seconds": topology_seconds,
            "selection_seconds": selection_seconds,
            "solve_seconds": item.seconds + topology_seconds + selection_seconds + a_seconds,
        }

    methods = {"direct": record(ROOT, (), 0., 0.)}
    costs = {"direct": scores[ROOT]}
    order = ("raw3", "soft3", "ranker3")
    offset = index % len(order)
    for name in (*order[offset:], *order[:offset]):
        ranks = choices[name]
        for i in ranks:
            if i not in points:
                points[i] = geometry.evaluate(menu.candidates[i].raw)
                scores[i] = endpoint_cost(case, points[i])
        began = time.perf_counter()
        chosen, _ = geometry.guarded_choice(root, [points[i] for i in ranks], menu.objective)
        guard_seconds = time.perf_counter() - began
        winner = next((i for i in ranks if points[i] is chosen), ROOT)
        methods[name] = record(winner, ranks, menu.search["seconds"], shortlist_seconds[name] + guard_seconds)
        costs[name] = scores[winner]
    return {
        "group": case.group, "blocks": case.blocks, "legalizer_sha256": item.layout_sha256,
        "search": menu.search, "pool_size": len(menu.candidates), "unique_a_calls": len(geometry.cache),
        "raw_and_ranker_differ": set(menu.raw) != set(ranked), "methods": methods, **costs,
    }


def replay(cases, folder, label_case, metadata):
    indexed = list(cases.selected)
    groups = group_ids(cases.data, indexed)
    config = {"groups": groups, "source": cases.source, **metadata}
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "config.json"
    if manifest.exists():
        if load(manifest) != config:
            raise ValueError("saved replay uses a different source or configuration")
    else:
        checkpoint(manifest, config)
    rows, jobs = {}, []
    for i, group in enumerate(groups):
        path = folder / f"{i:04d}.json"
        if path.exists():
            row = load(path)
            if row["group"] != group:
                raise ValueError("saved replay has a different layout group")
            rows[i] = row
        else:
            jobs.append((i, path))
    cases.selected = [indexed[i] for i, _ in jobs]
    for (i, path), item in zip(jobs, cases, strict=True):
        row = label_case(item, i)
        if row["group"] != groups[i]:
            raise ValueError("replay layout order changed")
        checkpoint(path, row)
        rows[i] = row
        print(f"{cases.source['split']} {len(rows):2d}/{len(groups)}  {row['blocks']:3d} blocks  "
              f"A={row.get('a_calls', row.get('unique_a_calls')):2d}", flush=True)
    return [rows[i] for i in range(len(groups))], config


def summarize(rows, seed):
    base = score_total(rows, "raw3")
    sizes = np.asarray([row["blocks"] for row in rows])
    strata = [np.flatnonzero(sizes == size) for size in np.unique(sizes)]
    rng = np.random.default_rng(seed)
    draw = np.concatenate([rng.choice(group, (20000, len(group))) for group in strata], axis=1)
    weights = np.exp((sizes[draw[0]] - sizes.max()) / 12.)
    raw = np.asarray([row["raw3"] for row in rows])
    reference = raw[draw] @ weights
    summary = {}
    for name in METHODS:
        values = np.asarray([row[name] for row in rows])
        weighted = score_total(rows, name)
        distribution = 100. * ((values[draw] @ weights) / reference - 1.)
        summary[name] = {
            "weighted": weighted, "relative_cost_percent": 100. * (weighted / base - 1.),
            "wins_ties_losses": outcomes(values - raw),
            "relative_ci95_percent": np.quantile(distribution, [.025, .975]).tolist(),
            **{field: sum(r["methods"][name][field] for r in rows) for field in (
                "a_calls", "shape_modes", "solve_seconds", "geometry_seconds", "selection_seconds",
            )},
        }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--train-per-scale", type=int, default=2)
    parser.add_argument("--validation-per-scale", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026112665)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    version = Path(__file__).resolve().parent
    output = args.output.resolve()
    if (output.exists() or not output.is_relative_to(version / "runs")
            or min(args.train_per_scale, args.validation_per_scale) < 1):
        parser.error("use positive case counts and a new report in the version's runs/")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    diagnostic = load(args.diagnostic)
    versions = version.parent
    sources = (Path(__file__).resolve(), versions / "v064_four_step_shortlist/search.py",
               versions / "v064_four_step_shortlist/audit.py", versions / "v053_topology_a_ranker/collection.py",
               versions / "v013_calibrated_quality/models.py", versions / "v061_uncapped_topology/search.py")
    evidence = {
        "diagnostic_sha256": sha256(args.diagnostic), "reference_sha256": sha256(args.reference),
        "source_sha256": {p.relative_to(versions).as_posix(): sha256(p) for p in sources},
        "seed": args.seed, "label_slots": LABEL_SLOTS, "raw_slots_kept": KEEP_RAW, "ridge": RIDGE,
    }
    reference = load_reference_model(args.reference)
    training = LegalizedCases(args.data, "training", SCALES, args.train_per_scale, args.seed)
    training_init = training.initialization_seconds
    fit_rows, fit_config = replay(training, output.parent / "partial/training",
                                  lambda item, _: train_case(item, reference), evidence)
    del training
    x = [features for row in fit_rows for features in row["features"]]
    labels = [label["gain_percent"] for row in fit_rows for label in row["labels"]]
    model_path = version / "checkpoints" / output.parent.name / "ranker.npz"
    metadata = {"role": ROLE, "training_split": "training", **fit_config}
    if model_path.exists():
        model = Regressor.load(model_path, FEATURE_NAMES, ROLE)
        if model.metadata != metadata:
            raise ValueError("existing ranker was trained on a different replay")
    else:
        model = Regressor.fit(x, labels, FEATURE_NAMES, ridge=RIDGE, random_features=0,
                              seed=args.seed, metadata=metadata)
        model.save(model_path)
    model_sha = sha256(model_path)
    print(f"Fit {len(labels)} candidate labels, {sum(g > 1e-7 for g in labels)} positive, "
          f"{len(fit_rows)} training cases", flush=True)
    prior_groups = set(diagnostic["config"]["groups"])
    validation_seed = args.seed + 1
    validation = LegalizedCases(args.data, "validation", SCALES, args.validation_per_scale, validation_seed)
    validation.selected = fresh_selection(validation.data, args.validation_per_scale, validation_seed,
                                          prior_groups | set(fit_config["groups"]))
    rows, val_config = replay(
        validation, output.parent / "partial/validation",
        lambda item, i: validate_case(item, i, reference, model),
        {**evidence, "model_sha256": model_sha, "validation_seed": validation_seed},
    )
    if any(len({row["methods"][k]["a_calls"] for k in METHODS[1:]}) != 1 for row in rows):
        raise ValueError("unmatched shortlist evaluation counts")
    report = {
        "training": fit_config, "validation": val_config, "training_labels": len(labels),
        "positive_training_labels": sum(g > 1e-7 for g in labels),
        "training_cases_with_positive": sum(any(l["gain_percent"] > 1e-7 for l in r["labels"]) for r in fit_rows),
        "training_a_calls": sum(r["a_calls"] for r in fit_rows), "training_initialization_seconds": training_init,
        "validation_initialization_seconds": validation.initialization_seconds,
        "model": model_path.relative_to(version).as_posix(), "model_sha256": model_sha,
        "changed_shortlists": sum(row["raw_and_ranker_differ"] for row in rows),
        "validation_unique_a_calls": sum(row["unique_a_calls"] for row in rows),
        "summary": summarize(rows, validation_seed), "rows": rows,
    }
    checkpoint(output, report)
    print(json.dumps(report["summary"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
