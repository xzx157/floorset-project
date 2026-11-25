"""Evaluate both frozen capacities and all sample sizes on independent replay."""

import argparse
import json
from pathlib import Path

import numpy as np

from project.scripts.experiment_store import save_json, sha256
from ..v055_topology_a_q.audit import outcomes
from ..v055_topology_a_q.cases import PROJECT
from ..v059_contact_a_oracle.collect import METHODS
from .policy import CAPACITY, Ranker
from .train import read_replay


def evaluate(rows, models, records, seed):
    sizes = np.asarray([row["blocks"] for row in rows])
    weights = np.exp((sizes - sizes.max()) / 12.)
    weights /= weights.sum()
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(sizes == n) for n in np.unique(sizes)]
    sample = np.concatenate([rng.choice(ids, (10000, len(ids))) for ids in strata], axis=1)
    sample_weights = weights[sample[0]]
    costs = {name: np.array([row[name] for row in rows]) for name in METHODS}
    greedy = costs["greedy_one"]
    sampled_greedy = greedy[sample] @ sample_weights
    for name, model in models.items():
        paths = [model.choose(row) for row in rows]
        costs[name] = np.array([row["terminals"][path]["cost"][0] for row, path in zip(rows, paths)])
        records[name]["validation_moves"] = sum(path != "stop" for path in paths)
    report = {}
    for name, values in costs.items():
        weighted = float(values @ weights)
        change = 100. * ((values[sample] @ sample_weights) / sampled_greedy - 1.)
        report[name] = {
            "weighted": weighted,
            "relative_cost_vs_greedy_percent": 100. * (weighted / float(greedy @ weights) - 1.),
            "ci95_vs_greedy_percent": np.quantile(change, [.025, .975]).tolist(),
            "wins_ties_losses_vs_greedy": outcomes(values - greedy),
            **records.get(name, {}),
        }
    return report


def plot(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(6.5, 3.8), constrained_layout=True)
    for name, title, color in (("ridge", "Ridge (23 parameters)", "#27678f"),
                               ("mlp8", "MLP (193 parameters)", "#bb6332")):
        rows = sorted((row for row in report.values() if row.get("capacity") == name),
                      key=lambda row: row["fit_cases"])
        x = [row["fit_cases"] for row in rows]
        values = [row["relative_cost_vs_greedy_percent"] for row in rows]
        low, high = zip(*(row["ci95_vs_greedy_percent"] for row in rows))
        axis.plot(x, values, "o-" if name == "ridge" else "s--", label=title, color=color)
        axis.fill_between(x, low, high, color=color, alpha=.13)
        axis.set_xticks(x, [f"{row['fit_cases']}\n({row['pairs']} candidate pairs)" for row in rows])
    axis.axhline(0., color="#555555", linestyle=":", linewidth=1., label="Matched greedy")
    axis.grid(axis="y", alpha=.18)
    axis.set(ylabel="Weighted Cost change vs. greedy (%)", xlabel="Training layouts",
             title="Contact candidate selection on held-out layouts")
    axis.legend(frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args(argv)
    output, figure = args.output.resolve(), args.figure.resolve()
    if (output == figure or any(path.exists() or not path.is_relative_to(PROJECT) for path in (output, figure))):
        parser.error("use new report and figure paths inside project/")
    fit_report = args.models / "summary.json"
    fitted = json.loads(fit_report.read_text(encoding="utf-8"))
    config, rows = read_replay(args.validation, "validation")
    if set(config["groups"]) & set(fitted["training_groups"]):
        raise ValueError("contact ranker validation overlaps training")
    if (fitted["reference_sha256"] != config["reference_sha256"]
            or any(config[name] != value for name, value in fitted["protocol"].items())):
        raise ValueError("different training and validation replay protocol")
    for name in ("initial", "manifest_sha256", "split_audit_sha256", "stage_one_checkpoint_sha256",
                 "legalizer_entry_sha256", "device"):
        if config["source"][name] != fitted["source"][name]:
            raise ValueError(f"contact ranker data source {name} changed")
    records = fitted["models"]
    if set(records) != {f"{kind}_{n}" for n in (72, 144, 216) for kind in CAPACITY}:
        raise ValueError("expected both capacities at each data level")
    models = {}
    for name, record in records.items():
        path = args.models / f"{name}.npz"
        if sha256(path) != record["sha256"]:
            raise ValueError(f"{name} differs from its frozen hash")
        models[name] = Ranker.load(path)
    summary = evaluate(rows, models, records, config["seed"])
    plot(summary, figure)
    report = {
        "cases": len(rows), "validation_groups": config["groups"], "source": config["source"],
        "fit_summary_sha256": sha256(fit_report),
        "training_replay_sha256": fitted["training_replay_sha256"],
        "validation_replay_sha256": sha256(args.validation / "replay.jsonl"),
        "figure_sha256": sha256(figure), "selected": fitted["selected"], "summary": summary,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
