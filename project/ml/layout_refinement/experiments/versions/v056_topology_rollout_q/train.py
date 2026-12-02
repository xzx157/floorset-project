"""Collect complete counterfactual rollouts on audited legalizer starts."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from project.scripts.experiment_store import save_json, sha256
from ..v013_calibrated_quality.objective import CalibratedObjective
from ..v020_reference_graph_ppo.runtime import load_reference_model, official_metrics, score_total
from ..v055_topology_a_q.cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, LegalizedCases
from ..v055_topology_a_q.search import GeometrySelection, SearchBudget, TopologySearch
from .policy import BREADTH, RAW, fit, pair_features


TRAIN_SCALES = tuple(np.linspace(21, 120, 24).round().astype(int).tolist())


@dataclass(frozen=True)
class Branch:
    pair: tuple[float, ...]
    raw: Branch | float
    breadth: Branch | float


def rollout_tree(search, state, terminal_cost):
    if state is None:
        return terminal_cost(state)
    menu = search.observe(state)
    if not menu.mask.any():
        return terminal_cost(state)
    raw = rollout_tree(search, search.expand(state, menu, RAW), terminal_cost)
    if not menu.mask[BREADTH]:
        return raw
    breadth = rollout_tree(search, search.expand(state, menu, BREADTH), terminal_cost)
    return Branch(tuple(pair_features(menu.features).tolist()), raw, breadth)


def back_up(tree, examples):
    if not isinstance(tree, Branch):
        return tree
    raw = back_up(tree.raw, examples)
    breadth = back_up(tree.breadth, examples)
    examples.append((tree.pair, 100. * math.log(raw / breadth)))
    return min(raw, breadth)


def predict_rollout(tree, policy):
    breadth_actions = 0
    while isinstance(tree, Branch):
        if policy.prefers_breadth(tree.pair):
            tree = tree.breadth
            breadth_actions += 1
        else:
            tree = tree.raw
    return tree, breadth_actions


def collect(cases, reference, budget, seed):
    if cases.source["split"] != "training":
        raise ValueError("rollout labels require audited internal training data")
    rows = []
    for index, item in enumerate(cases):
        problem = item.case.problem
        objective = CalibratedObjective(problem, reference)
        search = TopologySearch(problem, item.layout, objective, budget, seed + index)
        geometry = GeometrySelection(problem, item.layout, item.neural, objective, budget)
        labels = {}

        def terminal_cost(state):
            winner = geometry.choose(search.finalists(state)).winner
            key = id(winner)
            if key not in labels:
                metrics = official_metrics(item.case, winner.layout)
                if not metrics.is_feasible or not math.isfinite(metrics.cost) or metrics.cost <= 0.:
                    raise ValueError(f"invalid rollout endpoint for {item.case.group}")
                labels[key] = float(metrics.cost)
            return labels[key]

        tree = rollout_tree(search, search.initial, terminal_cost)
        examples = []
        oracle = back_up(tree, examples)
        row = {
            "group": item.case.group, "blocks": item.case.blocks,
            "legalizer_sha256": item.layout_sha256, "legalize_seconds": item.seconds,
            "encoding_error": search.failure, "unique_a_calls": 1 + len(geometry.cache),
            "pairs": len(examples), "oracle": oracle,
        }
        print(json.dumps(row), flush=True)
        rows.append({**row, "tree": tree})
    return rows


def split_rows(rows, scales, per_scale, seed):
    rng = np.random.default_rng(seed)
    held_out = set()
    for blocks in scales:
        pool = [index for index, row in enumerate(rows) if row["blocks"] == blocks]
        held_out.update(rng.choice(pool, per_scale, replace=False).tolist())
    return ([row for index, row in enumerate(rows) if index not in held_out],
            [row for index, row in enumerate(rows) if index in held_out])


def calibrate(policy, rows):
    examples = []
    for row in rows:
        back_up(row["tree"], examples)
    margins = [None, 0.]
    if examples:
        scores = policy.advantages(np.asarray([features for features, _ in examples]))
        positive = scores[scores > 0.]
        if positive.size:
            margins.extend(np.unique(np.quantile(positive, np.arange(1, 9) / 8.)).tolist())
    trials = []
    for margin in margins:
        candidate = replace(policy, margin=margin)
        outcomes = [predict_rollout(row["tree"], candidate) for row in rows]
        weighted = score_total([{"blocks": row["blocks"], "cost": cost}
                                for row, (cost, _) in zip(rows, outcomes)], "cost")
        trials.append({"margin": margin, "weighted": weighted,
                       "breadth_cases": sum(actions > 0 for _, actions in outcomes),
                       "breadth_actions": sum(actions for _, actions in outcomes)})
    selected = min(trials, key=lambda row: (row["weighted"], row["breadth_actions"]))
    return replace(policy, margin=selected["margin"]), trials


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--scales", type=int, nargs="+", default=TRAIN_SCALES)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--calibration-per-scale", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026112611)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if (not 0 < args.calibration_per_scale < args.per_scale or len(set(args.scales)) != len(args.scales)
            or output.exists() or not output.is_relative_to(PROJECT)):
        parser.error("use unique scales, separate fitting and calibration cases, and a new project output")

    torch.set_num_threads(2)
    cases = LegalizedCases(args.data, "training", args.scales, args.per_scale, args.seed)
    budget = SearchBudget()
    started = time.perf_counter()
    rows = collect(cases, load_reference_model(args.reference), budget, args.seed)
    collected = time.perf_counter()
    training, calibration = split_rows(rows, args.scales, args.calibration_per_scale, args.seed + 1)
    examples = []
    for row in training:
        back_up(row["tree"], examples)
    if not examples:
        raise ValueError("no distinct raw and shallow branches in the fitting cases")
    features, advantages = (np.asarray(values) for values in zip(*examples))
    policy, target_cap = fit(features, advantages)
    policy, trials = calibrate(policy, calibration)
    output.mkdir(parents=True)
    policy.save(output / "q.npz")
    replay = [{**row, "tree": asdict(row["tree"]) if isinstance(row["tree"], Branch) else row["tree"]}
              for row in rows]
    save_json(output / "replay.json", replay)
    report = {
        "source": cases.source, "budget": asdict(budget), "reference_sha256": sha256(args.reference),
        "q_sha256": sha256(output / "q.npz"), "replay_sha256": sha256(output / "replay.json"),
        "seed": args.seed, "scales": args.scales, "per_scale": args.per_scale,
        "calibration_per_scale": args.calibration_per_scale, "cases": len(rows),
        "fit_cases": len(training), "calibration_cases": len(calibration),
        "fit_pairs": len(examples), "positive": int((advantages > 1e-7).sum()),
        "negative": int((advantages < -1e-7).sum()), "target_cap": target_cap,
        "margin": policy.margin, "calibration": trials,
        "collection_seconds": collected - started, "fit_seconds": time.perf_counter() - collected,
        "calibration_groups": [row["group"] for row in calibration],
        "rows": [{key: value for key, value in row.items() if key != "tree"} for row in rows],
    }
    save_json(output / "summary.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}), flush=True)


if __name__ == "__main__":
    main()
