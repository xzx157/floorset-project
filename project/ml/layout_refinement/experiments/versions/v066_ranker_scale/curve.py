"""Measure data and model-capacity effects for the frozen third-slot ranker."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from project.scripts.experiment_store import fingerprint, sha256
from ..v013_calibrated_quality.models import Regressor
from ..v020_reference_graph_ppo.runtime import load_reference_model, score_total
from ..v053_topology_a_ranker.collection import FEATURE_NAMES
from ..v055_topology_a_q.audit import outcomes
from ..v055_topology_a_q.cases import DATA_ROOT, REFERENCE_MODEL, SCALES, LegalizedCases
from ..v061_uncapped_topology.search import GeometryPool
from ..v064_four_step_shortlist.audit import ROOT, checkpoint
from ..v064_four_step_shortlist.search import make_menu
from ..v065_four_step_a_ranker.train import (
    KEEP_RAW, LABEL_SLOTS, RIDGE, ROLE as PARENT_ROLE, endpoint_cost, features,
    fresh_selection, group_ids, load, replay, train_case,
)


VERSION = Path(__file__).resolve().parent
PARENT = VERSION.parent / "v065_four_step_a_ranker"
DEFAULT_PARENT_RUN = PARENT / "runs/20261126_train24_val48"
DEFAULT_DIAGNOSTIC = VERSION.parent / "v064_four_step_shortlist/runs/20261126_internal48_cache12/summary.json"
CAPACITIES = {"linear": 0, "rff64": 64}
COUNTS = (24, 48, 72)
ROLE = "four_step_a_gain_scaling"


def original_labels(training, parent_run, prior, local, reference, evidence):
    expected = prior["training"]
    if (group_ids(training.data, training.selected) != expected["groups"]
            or training.source != expected["source"]
            or evidence["reference_sha256"] != expected["reference_sha256"]
            or LABEL_SLOTS != expected["label_slots"]):
        raise ValueError("the 24-case starting cohort differs from v065")
    if any(sha256(VERSION.parent / path) != digest for path, digest in expected["source_sha256"].items()):
        raise ValueError("the v065 label collection sources changed")
    saved = parent_run / "partial/training"
    files = [saved / f"{i:04d}.json" for i in range(COUNTS[0])]
    if all(p.is_file() for p in files):
        if load(saved / "config.json") != expected:
            raise ValueError("cached v065 labels have a different manifest")
        rows = [load(p) for p in files]
        if ([row["group"] for row in rows] != expected["groups"]
                or sum(len(row["labels"]) for row in rows) != prior["training_labels"]):
            raise ValueError("cached v065 labels have different case IDs or counts")
        return rows, len(rows)
    rows, _ = replay(training, local / "base", lambda item, _: train_case(item, reference), evidence)
    return rows, 0


def train_models(cohorts, directory, seed, evidence):
    models, fits, model_info = {}, {}, {}
    for count, data in cohorts.items():
        x = [row_features for row in data for row_features in row["features"]]
        y = [label["gain_percent"] for row in data for label in row["labels"]]
        if len(data) != count or len(x) != len(y) or len(set(row["group"] for row in data)) != count:
            raise ValueError("invalid training cohort or feature count")
        fit = {
            "groups": [row["group"] for row in data], "labels": len(y),
            "positive_labels": sum(gain > 1e-7 for gain in y),
            "positive_cases": sum(any(label["gain_percent"] > 1e-7 for label in row["labels"]) for row in data),
            "a_calls": sum(row["a_calls"] for row in data), "labels_sha256": fingerprint(data),
        }
        fits[str(count)] = fit
        for name, extra in CAPACITIES.items():
            key = f"{name}_{count}"
            path = directory / f"{key}.npz"
            metadata = {"role": ROLE, "training_split": "training", **evidence, **fit,
                        "training_cases": count, "random_features": extra, "ridge": RIDGE}
            if path.exists():
                model = Regressor.load(path, FEATURE_NAMES, ROLE)
                if model.metadata != metadata:
                    raise ValueError(f"existing {key} uses a different training cohort")
            else:
                model = Regressor.fit(x, y, FEATURE_NAMES, ridge=RIDGE,
                                      random_features=extra, seed=seed, metadata=metadata)
                model.save(path)
            models[key] = model
            model_info[key] = {"path": path.relative_to(VERSION).as_posix(), "sha256": sha256(path),
                               "coefficients": model.coefficients.size + model.intercept.size}
        print(f"Fit {count} training cases, {fit['labels']} labels, {fit['positive_labels']} positive", flush=True)
    return models, fits, model_info


def compare(item, index, reference, models):
    case = item.case
    menu = make_menu(case.problem, item.layout, reference)
    choices = {"raw3": menu.raw, "soft3": menu.diversified}
    selection = {"raw3": menu.raw_select_seconds, "soft3": menu.diversified_select_seconds}
    began = time.perf_counter()
    x = features(menu, item) if len(menu.raw) > KEEP_RAW else None
    shared_seconds = time.perf_counter() - began
    keep = menu.raw[:KEEP_RAW]
    for name, model in models.items():
        began = time.perf_counter()
        ranks = keep
        if x is not None:
            predicted = model.predict(x)[:, 0]
            ranks = (*keep, KEEP_RAW + int(np.argmax(predicted[KEEP_RAW:])))
        choices[name] = ranks
        selection[name] = menu.diversified_select_seconds + shared_seconds + (time.perf_counter() - began)

    pool = GeometryPool(case.problem, item.neural)
    root = pool.evaluate(item.layout)
    points = {ROOT: root}
    costs = {ROOT: endpoint_cost(case, root)}
    outcomes_by_method = {"direct": costs[ROOT]}

    def work(winner, ranks, search_seconds, choice_seconds):
        measured = [points[i].work for i in (ROOT, *ranks)]
        a_seconds = pool.setup_seconds + sum(point["seconds"] for point in measured)
        return {
            "rank": winner + 1, "ranks": [rank + 1 for rank in ranks], "a_calls": len(measured),
            "shape_modes": sum(point["shape_modes"] for point in measured), "geometry_seconds": a_seconds,
            "selection_seconds": choice_seconds, "topology_seconds": search_seconds,
            "solve_seconds": item.seconds + search_seconds + choice_seconds + a_seconds,
        }

    methods = {"direct": work(ROOT, (), 0., 0.)}
    order = tuple(choices)
    offset = index % len(order)
    for name in (*order[offset:], *order[:offset]):
        ranks = choices[name]
        for rank in ranks:
            if rank not in points:
                point = pool.evaluate(menu.candidates[rank].raw)
                points[rank], costs[rank] = point, endpoint_cost(case, point)
        began = time.perf_counter()
        chosen, _ = pool.guarded_choice(root, [points[rank] for rank in ranks], menu.objective)
        guard_seconds = time.perf_counter() - began
        winner = next((rank for rank in ranks if points[rank] is chosen), ROOT)
        methods[name] = work(winner, ranks, menu.search["seconds"], selection[name] + guard_seconds)
        outcomes_by_method[name] = costs[winner]
    best = min(choices, key=outcomes_by_method.__getitem__)
    if len({methods[name]["a_calls"] for name in choices}) != 1:
        raise ValueError("finalist work counts differ")
    return {
        "group": case.group, "blocks": case.blocks, "case_index": index, "legalizer_sha256": item.layout_sha256,
        "search": menu.search, "pool_size": len(menu.candidates), "unique_a_calls": len(pool.cache),
        "methods": methods, "oracle_method": best, "oracle": outcomes_by_method[best], **outcomes_by_method,
    }


def summarize(rows, seed, models):
    names = ("direct", "raw3", "soft3", *models, "oracle")
    sizes = np.asarray([row["blocks"] for row in rows])
    strata = [np.flatnonzero(sizes == size) for size in np.unique(sizes)]
    rng = np.random.default_rng(seed)
    draw = np.concatenate([rng.choice(group, (20000, len(group))) for group in strata], axis=1)
    weights = np.exp((sizes[draw[0]] - sizes.max()) / 12.)
    original = {name: np.asarray([row[name] for row in rows]) for name in names}
    sampled = {name: value[draw] @ weights for name, value in original.items()}
    weighted = {name: score_total(rows, name) for name in names}

    def paired(name, base):
        values = 100. * (sampled[name] / sampled[base] - 1.)
        return {
            "relative_cost_percent": 100. * (weighted[name] / weighted[base] - 1.),
            "relative_ci95_percent": np.quantile(values, [.025, .975]).tolist(),
            "wins_ties_losses": outcomes(original[name] - original[base]),
        }

    summary = {}
    for name in names:
        result = {"weighted": weighted[name], **paired(name, "raw3")}
        if name != "oracle":
            result.update({field: sum(row["methods"][name][field] for row in rows) for field in (
                "a_calls", "shape_modes", "solve_seconds",
            )})
            result["changed_shortlists"] = sum(
                set(row["methods"][name]["ranks"]) != set(row["methods"]["raw3"]["ranks"]) for row in rows
            )
        summary[name] = result
    effects = {
        f"{name}_{high}_vs_{low}": paired(f"{name}_{high}", f"{name}_{low}")
        for name in CAPACITIES for low, high in ((24, 48), (48, 72), (24, 72))
    }
    effects.update({f"rff64_vs_linear_{n}": paired(f"rff64_{n}", f"linear_{n}") for n in COUNTS})
    return summary, effects


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--parent-run", type=Path, default=DEFAULT_PARENT_RUN)
    parser.add_argument("--diagnostic", type=Path, default=DEFAULT_DIAGNOSTIC)
    parser.add_argument("--seed", type=int, default=2026112667)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(VERSION / "runs"):
        parser.error("use a new report inside this version's runs/")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    parent_path = args.parent_run / "summary.json"
    prior = load(parent_path)
    diagnostic = load(args.diagnostic)
    if sha256(args.diagnostic) != prior["training"]["diagnostic_sha256"]:
        raise ValueError("the prior diagnostic differs from the v065 training manifest")
    parent_model_path = PARENT / prior["model"]
    parent_model = None
    if parent_model_path.is_file():
        if sha256(parent_model_path) != prior["model_sha256"]:
            raise ValueError("the archived v065 model fingerprint changed")
        parent_model = Regressor.load(parent_model_path, FEATURE_NAMES, PARENT_ROLE)
    sources = (Path(__file__).resolve(), PARENT / "train.py",
               VERSION.parent / "v013_calibrated_quality/models.py",
               VERSION.parent / "v064_four_step_shortlist/search.py")
    evidence = {
        "source_sha256": {p.relative_to(VERSION.parent).as_posix(): sha256(p) for p in sources},
        "parent_summary_sha256": sha256(parent_path), "diagnostic_sha256": sha256(args.diagnostic),
        "reference_sha256": sha256(args.reference), "seed": args.seed,
    }
    reference = load_reference_model(args.reference)
    training = LegalizedCases(args.data, "training", SCALES, 2, prior["training"]["seed"])
    train_source, train_init = training.source, training.initialization_seconds
    local = output.parent / "partial"
    base, reused = original_labels(training, args.parent_run, prior, local, reference, evidence)
    base_ids = set(prior["training"]["groups"])
    second = fresh_selection(training.data, 2, args.seed, base_ids)
    second_ids = set(group_ids(training.data, second))
    third = fresh_selection(training.data, 2, args.seed + 1, base_ids | second_ids)
    training.selected = sorted((*second, *third))
    print(f"Reused {reused} training cases, collecting 48 additional layouts", flush=True)
    extra, extra_config = replay(training, local / "extra", lambda item, _: train_case(item, reference), evidence)
    del training
    cohorts = {
        24: base, 48: [*base, *(row for row in extra if row["group"] in second_ids)], 72: [*base, *extra],
    }
    directory = VERSION / "checkpoints" / output.parent.name
    models, fits, model_info = train_models(cohorts, directory, args.seed, {**evidence, "source": train_source})
    duplicate_error = None
    if parent_model is not None:
        x = [vector for row in base for vector in row["features"]]
        duplicate_error = float(np.max(np.abs(parent_model.predict(x) - models["linear_24"].predict(x))))
    del cohorts
    excluded = set((*diagnostic["config"]["groups"], *prior["validation"]["groups"], *fits["72"]["groups"]))
    validation_seed = args.seed + 2
    validation = LegalizedCases(args.data, "validation", SCALES, 4, validation_seed)
    validation.selected = fresh_selection(validation.data, 4, validation_seed, excluded)
    rows, val_config = replay(
        validation, local / "validation", lambda item, i: compare(item, i, reference, models),
        {**evidence, "validation_seed": validation_seed, "models": model_info},
    )
    summary, effects = summarize(rows, validation_seed, models)
    checkpoint(output, {
        "config": evidence, "extra_training": extra_config, "training": fits, "validation": val_config,
        "reused_training_cases": reused, "additional_training_a_calls": sum(row["a_calls"] for row in extra),
        "linear24_max_prediction_delta_vs_v065": duplicate_error,
        "training_initialization_seconds": train_init, "validation_initialization_seconds": validation.initialization_seconds,
        "models": model_info, "validation_unique_a_calls": sum(row["unique_a_calls"] for row in rows),
        "summary": summary, "effects": effects, "rows": rows,
    })
    print(summary, flush=True)
    print(effects, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
