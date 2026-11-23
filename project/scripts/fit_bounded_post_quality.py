"""Fit bounded tree forecasts using only existing whole-problem training groups."""

import argparse
import json
from pathlib import Path
import numpy as np

from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import POST_FEATURES
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.models import Regressor
from project.ml.layout_refinement.experiments.versions.v014_bounded_quality.models import Forest, predicted_components
from project.scripts.fit_post_sizing_quality import ranking, scores as regression_scores
from project.scripts.experiment_store import sha256

ROOT = Path(__file__).resolve().parents[2]
VERSION = ROOT / "project/ml/layout_refinement/experiments/versions/v014_bounded_quality"


def scores(model, records, blend, risk):
    residuals = model.tree_predictions(np.array([r["features"] for r in records]))
    physical = predicted_components([r["raw_metrics"] for r in records], residuals)
    refs = np.array([r["predicted_references"] for r in records])
    quality = 1 + .5 * np.maximum(physical[:, :, :2] / refs - 1, 0).sum(axis=2)
    costs = np.minimum(quality * np.exp(2 * physical[:, :, 2]), 9.999999)
    raw = np.array([r["calibrated_raw_cost"] for r in records])
    return (1 - blend) * raw + blend * (costs.mean(axis=0) + risk * costs.std(axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--previous-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists() or any(not p.resolve().is_relative_to(ROOT / "project") for p in (args.output, args.report)):
        parser.error("choose new project output files")
    read = lambda p: [json.loads(s) for s in (p / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    training, validation = read(args.training), read(args.validation)
    configs = [json.loads((p / "config.json").read_text(encoding="utf-8")) for p in (args.training, args.validation)]
    if [c["split"] for c in configs] != ["training", "validation"]:
        raise ValueError("training and internal validation roles are required")
    for key in ("actor_sha256", "reference_sha256", "search_config", "annealing", "feature_names", "sizing_seconds"):
        if configs[0][key] != configs[1][key]:
            raise ValueError("collection mismatch: " + key)
    if {r["group"] for r in training} & {r["group"] for r in validation}:
        raise ValueError("whole-problem split overlap")
    previous = Regressor.load(args.previous_model, POST_FEATURES, "post_sizing")
    heldout = set(previous.metadata["heldout_training_groups"])
    fit = [r for r in training if r["group"] not in heldout and r["target"] is not None]
    check = [r for r in training if r["group"] in heldout]
    x, y = np.array([r["features"] for r in fit]), np.array([r["target"] for r in fit])
    trials = []
    for depth, leaf in ((3, 16), (4, 8), (5, 4)):
        model = Forest.fit(x, y, POST_FEATURES, max_depth=depth, min_leaf=leaf)
        for blend in (0., .25, .5, 1.):
            for risk in (0., .5, 1.):
                evidence = ranking(check, scores(model, check, blend, risk))
                loss = evidence["weighted_top1_regret"] + .5 * evidence["weighted_top3_regret"]
                trials.append(dict(max_depth=depth, min_leaf=leaf, blend=blend, risk=risk, ranking=evidence, selection_loss=loss))
    selected = min(trials, key=lambda t: (t["selection_loss"], -t["min_leaf"], -t["risk"], -t["blend"]))
    metadata = dict(role="post_sizing", training_split="training", target="post_sizing_component_residual/v1",
                    target_names=["log_wire_ratio", "log_bbox_ratio", "soft_relative_delta"],
                    reference_model_sha256=configs[0]["reference_sha256"], actor_sha256=configs[0]["actor_sha256"],
                    search_config=configs[0]["search_config"], annealing=configs[0]["annealing"],
                    target_sizing_seconds=configs[0]["sizing_seconds"], blend=selected["blend"], risk=selected["risk"],
                    training_records_sha256=sha256(args.training / "records.jsonl"),
                    heldout_training_groups=sorted(heldout),
                    selection="same six scale-stratified heldout training problems; weighted top1 + .5*top3 regret",
                    source_sha256={p.name: sha256(p) for p in sorted(VERSION.glob("*.py"))})
    valid = [r for r in training if r["target"] is not None]
    model = Forest.fit(np.array([r["features"] for r in valid]), np.array([r["target"] for r in valid]),
                       POST_FEATURES, max_depth=selected["max_depth"], min_leaf=selected["min_leaf"], metadata=metadata)
    evaluation = {}
    for split, rows in (("training", training), ("validation", validation)):
        successful = [r for r in rows if r["target"] is not None]
        predicted = model.predict(np.array([r["features"] for r in successful]))
        actual = np.array([r["target"] for r in successful])
        evaluation[split] = dict(calibrated_raw=ranking(rows, [r["calibrated_raw_cost"] for r in rows]),
                                regression=ranking(rows, regression_scores(previous, rows, previous.metadata["blend"])),
                                bounded=ranking(rows, scores(model, rows, metadata["blend"], metadata["risk"])),
                                component_rmse=np.sqrt(((predicted - actual) ** 2).mean(axis=0)).tolist(),
                                raw_component_rmse=np.sqrt((actual ** 2).mean(axis=0)).tolist())
    model.save(args.output)
    report = dict(model_sha256=sha256(args.output), metadata=model.metadata, selected=selected,
                  training_trials=trials, evaluation=evaluation,
                  validation_records_sha256=sha256(args.validation / "records.jsonl"), source_sha256=sha256(Path(__file__)))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(dict(model_sha256=report["model_sha256"], selected={k: selected[k] for k in
          ("max_depth", "min_leaf", "blend", "risk", "selection_loss")}, evaluation=evaluation)), flush=True)


if __name__ == "__main__":
    main()
