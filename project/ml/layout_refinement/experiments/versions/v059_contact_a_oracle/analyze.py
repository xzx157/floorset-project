"""Separate gains from changed geometry, choice of family, and a second move."""

import argparse
import json
from pathlib import Path

import numpy as np

from project.scripts.experiment_store import save_json, sha256
from ..v055_topology_a_q.audit import outcomes
from ..v055_topology_a_q.cases import PROJECT
from .search import FAMILIES


def analyze(rows, seed):
    blocks = np.asarray([row["blocks"] for row in rows])
    weights = np.exp((blocks - blocks.max()) / 12.)
    weights /= weights.sum()
    direct = np.asarray([row["direct"] for row in rows])
    menu_stop = np.asarray([row["menu_stop"] for row in rows])
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(blocks == n) for n in np.unique(blocks)]
    sample = np.concatenate([rng.choice(ids, (10000, len(ids))) for ids in strata], axis=1)
    sample_weights = weights[sample[0]]

    def compare(costs, baseline):
        weighted_delta = (costs - baseline) * weights
        top = np.argsort(-np.abs(weighted_delta))[:5]
        return {
            "cost": float(costs @ weights), "baseline_cost": float(baseline @ weights),
            "reduction_percent": float(100. * (1. - (costs @ weights) / (baseline @ weights))),
            "reduction_ci95_percent": np.quantile(
                100. * (1. - (costs[sample] @ sample_weights) / (baseline[sample] @ sample_weights)),
                [.025, .975],
            ).tolist(),
            "wins_ties_losses": outcomes(costs - baseline),
            "largest_contributions": [
                {"group": rows[i]["group"], "blocks": int(blocks[i]), "cost": float(costs[i]),
                 "baseline_cost": float(baseline[i]), "weighted_delta": float(weighted_delta[i])}
                for i in top if abs(costs[i] - baseline[i]) > 1e-8
            ],
        }

    routed_one, routed_two = direct.copy(), direct.copy()
    family_rows = {family: [] for family in FAMILIES}
    both_available = 0
    second_without_first = 0
    for i, row in enumerate(rows):
        terminals = row["terminals"]
        first = row["frontiers"]["root"]["choices"]
        both_available += len(first) == len(FAMILIES)
        for family in first:
            family_rows[family].append(np.asarray(terminals[family]["cost"]) - terminals["stop"]["cost"])
        routed_one[i] = min((direct[i], *(terminals[name]["cost"][0] for name in first)))
        routed_two[i] = min((routed_one[i], *(terminals[name]["cost"][0] for name in row["depth_two_unique"])))
        second_without_first += routed_one[i] >= direct[i] - 1e-8 and routed_two[i] < direct[i] - 1e-8
    per_family = {}
    for family, deltas in family_rows.items():
        per_family[family] = {
            "cases": len(deltas),
            "wins_ties_losses_vs_menu_stop": outcomes(np.asarray(deltas)[:, 0]) if deltas else [0, 0, 0],
            "mean_cost_wire_gap_area_gap_vrel_delta": np.mean(deltas, axis=0).tolist() if deltas else None,
        }
    return {
        "cases": len(rows), "both_families_available": int(both_available),
        "second_step_beats_direct_without_first_step_gain": int(second_without_first),
        "root_only_control": compare(menu_stop, direct),
        "one_move_or_direct_oracle": compare(routed_one, direct),
        "two_moves_or_direct_oracle": compare(routed_two, direct),
        "second_move_value": compare(routed_two, routed_one),
        "families": per_family,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("use a new report inside project/")
    report, groups = {}, {}
    for role, folder in (("training", args.train), ("validation", args.validation)):
        metadata = folder / "config.json"
        replay = folder / "replay.jsonl"
        config = json.loads(metadata.read_text(encoding="utf-8"))
        with replay.open("r", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if config["source"]["split"] != role or [row["group"] for row in rows] != config["groups"]:
            raise ValueError(f"incomplete or mismatched {role} replay")
        groups[role] = set(config["groups"])
        report[role] = {
            "config_sha256": sha256(metadata), "replay_sha256": sha256(replay), **analyze(rows, config["seed"]),
        }
    if groups["training"] & groups["validation"]:
        raise ValueError("case groups overlap across splits")
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    for role, results in report.items():
        print(role, {name: results[name] for name in ("both_families_available", "families",
                                                      "second_step_beats_direct_without_first_step_gain")})
        print({name: results[name]["reduction_percent"] for name in (
            "root_only_control", "one_move_or_direct_oracle", "two_moves_or_direct_oracle", "second_move_value",
        )})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
