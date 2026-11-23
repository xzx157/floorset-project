"""Select a post-sizing predictor by grouped training ranking regret."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import POST_FEATURES
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.models import Regressor
from project.scripts.experiment_store import sha256

ROOT = Path(__file__).resolve().parents[2]


def scores(model, records, blend=1.):
    physical = np.array([r["raw_metrics"] for r in records], dtype=float)
    output = model.predict(np.array([r["features"] for r in records]))
    physical[:, :2] *= np.exp(np.clip(output[:, :2], -4., 4.))
    physical[:, 2] = np.clip(physical[:, 2] + output[:, 2], 0, 1)
    references = np.array([r["predicted_references"] for r in records])
    quality = 1 + .5 * np.maximum(physical[:, :2] / references - 1, 0).sum(axis=1)
    predicted = np.minimum(quality * np.exp(2 * physical[:, 2]), 9.999999)
    raw = np.array([r["calibrated_raw_cost"] for r in records])
    return (1 - blend) * raw + blend * predicted


def ranking(records, predicted):
    groups = {}
    for i, r in enumerate(records):
        groups.setdefault(r["group"], []).append(i)
    regrets = {1: [], 3: [], 6: []}
    blocks = []
    correlations, correct, pairs = [], 0., 0
    for indices in groups.values():
        blocks.append(records[indices[0]]["blocks"])
        truth = np.array([records[i]["actual_cost"] for i in indices])
        estimated = np.asarray(predicted)[indices]
        order = np.argsort(estimated, kind="stable")
        for k in regrets:
            regrets[k].append(float(truth[order[:k]].min() - truth.min()))
        if np.ptp(truth) > 1e-8 and np.ptp(estimated) > 1e-8:
            correlations.append(float(np.corrcoef(rankdata(truth), rankdata(estimated))[0, 1]))
        for a in range(len(indices)):
            for b in range(a):
                if abs(truth[a] - truth[b]) > 1e-7:
                    product = (truth[a] - truth[b]) * (estimated[a] - estimated[b])
                    correct += 1. if product > 0 else (.5 if product == 0 else 0.)
                    pairs += 1
    weights = np.exp((np.array(blocks) - max(blocks)) / 12)
    return dict(groups=len(groups), candidates=len(records),
                top1_regret=float(np.mean(regrets[1])), top3_regret=float(np.mean(regrets[3])),
                top6_regret=float(np.mean(regrets[6])), mean_spearman=float(np.mean(correlations)) if correlations else None,
                pairwise_accuracy=correct / pairs if pairs else None, comparable_pairs=pairs,
                weighted_top1_regret=float(np.average(regrets[1], weights=weights)),
                weighted_top3_regret=float(np.average(regrets[3], weights=weights)),
                weighted_top6_regret=float(np.average(regrets[6], weights=weights)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists() or any(not p.resolve().is_relative_to(ROOT / "project") for p in (args.output, args.report)):
        parser.error("choose new project output files")
    train_config = json.loads((args.training / "config.json").read_text(encoding="utf-8"))
    val_config = json.loads((args.validation / "config.json").read_text(encoding="utf-8"))
    if train_config["split"] != "training" or val_config["split"] != "validation":
        raise ValueError("training and internal validation roles must be disjoint")
    for key in ("reference_sha256", "actor_sha256", "feature_names", "search_config", "annealing", "sizing_seconds"):
        if train_config[key] != val_config[key]:
            raise ValueError("mismatched collection configuration: " + key)
    read = lambda directory: [json.loads(s) for s in (directory / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    training, validation = read(args.training), read(args.validation)
    unique = sorted({r["group"] for r in training})
    if len(unique) < 10 or set(unique) & {r["group"] for r in validation}:
        raise ValueError("insufficient independent training groups or split overlap")
    rng, heldout = np.random.default_rng(20261124), set()
    for n in sorted({r["blocks"] for r in training}):
        pool = sorted({r["group"] for r in training if r["blocks"] == n})
        heldout.update(rng.choice(pool, max(1, len(pool) // 5), replace=False))
    fitting = [r for r in training if r["group"] not in heldout and r["target"] is not None]
    checking = [r for r in training if r["group"] in heldout]
    x = np.array([r["features"] for r in fitting])
    y = np.array([r["target"] for r in fitting])
    trials = []
    for ridge in (.0001, .001, .01, .1):
        model = Regressor.fit(x, y, POST_FEATURES, ridge=ridge)
        for blend in (0., .25, .5, 1.):
            evidence = ranking(checking, scores(model, checking, blend))
            trials.append(dict(ridge=ridge, blend=blend, ranking=evidence,
                               selection_loss=evidence["weighted_top1_regret"] + .5 * evidence["weighted_top3_regret"]))
    selected = min(trials, key=lambda t: (t["selection_loss"], -t["blend"], -t["ridge"]))
    metadata = dict(role="post_sizing", training_split="training", target="post_sizing_component_residual/v1",
                    target_names=["log_wire_ratio", "log_bbox_ratio", "soft_relative_delta"],
                    reference_model_sha256=train_config["reference_sha256"], actor_sha256=train_config["actor_sha256"],
                    search_config=train_config["search_config"], annealing=train_config["annealing"],
                    target_sizing_seconds=train_config["sizing_seconds"],
                    training_groups=len(unique), training_records_sha256=sha256(args.training / "records.jsonl"),
                    failed_training_rows=sum(r["target"] is None for r in training),
                    blend=selected["blend"], selected_ridge=selected["ridge"],
                    selection="exp(N/12)-weighted top1_regret + .5*top3_regret on heldout training problems stratified by scale",
                    heldout_training_groups=sorted(heldout), trials=trials)
    fitted = [r for r in training if r["target"] is not None]
    model = Regressor.fit(np.array([r["features"] for r in fitted]), np.array([r["target"] for r in fitted]),
                          POST_FEATURES, ridge=selected["ridge"], metadata=metadata)
    evaluation = {}
    for split, records in (("training", training), ("validation", validation)):
        valid = [r for r in records if r["target"] is not None]
        estimated = model.predict(np.array([r["features"] for r in valid]))
        target = np.array([r["target"] for r in valid])
        evaluation[split] = dict(
            old_raw=ranking(records, [r["old_raw_cost"] for r in records]),
            calibrated_raw=ranking(records, [r["calibrated_raw_cost"] for r in records]),
            predicted_post=ranking(records, scores(model, records, metadata["blend"])),
            component_rmse=np.sqrt(((estimated - target) ** 2).mean(axis=0)).tolist(),
            raw_component_rmse=np.sqrt((target ** 2).mean(axis=0)).tolist(),
            successful_candidates=len(valid), failed_candidates=len(records) - len(valid))
    model.save(args.output)
    report = dict(model=str(args.output), model_sha256=sha256(args.output), metadata=metadata, evaluation=evaluation,
                  validation_records_sha256=sha256(args.validation / "records.jsonl"),
                  source_sha256={str(Path(__file__).relative_to(ROOT)): sha256(Path(__file__))})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(dict(model_sha256=report["model_sha256"], selected={k: selected[k] for k in ("ridge", "blend", "selection_loss")}, evaluation=evaluation)), flush=True)


if __name__ == "__main__":
    main()
