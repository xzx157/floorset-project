"""Fit and freeze capacity and sample-size curves on the training replay."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from project.scripts.experiment_store import save_json, sha256
from ..v020_reference_graph_ppo.runtime import score_total
from ..v055_topology_a_q.cases import PROJECT
from ..v059_contact_a_oracle.search import FEATURES
from .policy import CAPACITY, fit


def read_replay(folder, split):
    config_path, replay = folder / "config.json", folder / "replay.jsonl"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    with replay.open("r", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if (config["source"]["split"] != split or config["features"] != list(FEATURES)
            or [row["group"] for row in rows] != config["groups"]
            or len(set(config["groups"])) != len(rows)):
        raise ValueError(f"invalid {split} contact replay")
    return config, rows


def splits(rows, seed):
    rng = np.random.default_rng(seed)
    sizes = sorted({row["blocks"] for row in rows})
    pools, held_out = [], []
    for size in sizes:
        group = [row for row in rows if row["blocks"] == size]
        if len(group) != 12:
            raise ValueError("learning curve requires 12 training cases per scale")
        ordered = [group[i] for i in rng.permutation(len(group))]
        pools.append(ordered[:9])
        held_out.extend(ordered[9:])
    return pools, held_out


def calibrate(model, rows):
    scores = [score for row in rows for score in model.menu_scores(row).values() if score > 0.]
    thresholds = [None, 0.]
    if scores:
        thresholds.extend(np.unique(np.quantile(scores, np.arange(1, 9) / 8.)).tolist())
    trials = []
    for threshold in thresholds:
        chooser = replace(model, threshold=threshold)
        paths = [chooser.choose(row) for row in rows]
        outcomes = [{"blocks": row["blocks"], "cost": row["terminals"][path]["cost"][0]}
                    for row, path in zip(rows, paths)]
        trials.append({"threshold": threshold, "weighted": score_total(outcomes, "cost"),
                       "moves": sum(path != "stop" for path in paths)})
    result = min(trials, key=lambda row: (row["weighted"], row["moves"]))
    return replace(model, threshold=result["threshold"]), result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026112644)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("use a new checkpoints path inside project/")
    torch.set_num_threads(2)
    config, rows = read_replay(args.training, "training")
    pools, calibration = splits(rows, args.seed)
    output.mkdir(parents=True)
    candidates = {}
    for per_size in (3, 6, 9):
        fitting = [row for pool in pools for row in pool[:per_size]]
        for capacity in CAPACITY:
            model, counts = fit(fitting, capacity, args.seed)
            model, gate = calibrate(model, calibration)
            name = f"{capacity}_{len(fitting)}"
            path = output / f"{name}.npz"
            model.save(path)
            candidates[name] = {
                "capacity": capacity, "fit_cases": len(fitting), "calibration": gate,
                "sha256": sha256(path), **counts,
            }
            print(name, candidates[name], flush=True)
    selected = min(candidates, key=lambda name: (
        candidates[name]["calibration"]["weighted"], candidates[name]["calibration"]["moves"],
        candidates[name]["params"], -candidates[name]["fit_cases"],
    ))
    report = {
        "seed": args.seed, "source": config["source"], "reference_sha256": config["reference_sha256"],
        "protocol": {name: config[name] for name in ("features", "menu_fraction", "trials_per_family", "code_sha256")},
        "training_groups": config["groups"], "calibration_groups": [row["group"] for row in calibration],
        "training_replay_sha256": sha256(args.training / "replay.jsonl"),
        "models": candidates, "selected": selected,
    }
    save_json(output / "summary.json", report)
    print("selected", selected, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
