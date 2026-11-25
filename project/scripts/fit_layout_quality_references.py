"""Fit input-only reference baselines; internal validation never enters fitting."""

import argparse
import json
from pathlib import Path
import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import REFERENCE_FEATURES, reference_features
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.models import grouped_fit
from project.scripts.experiment_store import sha256

ROOT = Path(__file__).resolve().parents[2]
VERSION = ROOT / "project/ml/layout_refinement/experiments/versions/v013_calibrated_quality"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "project/ml/initial_placement/data/transformer")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--per-shard", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists() or args.per_shard < 1 or any(
            not p.resolve().is_relative_to(ROOT / "project") for p in (args.output, args.report)):
        parser.error("use new project paths and positive sample counts")
    all_data, selections, audits = {}, {}, {}
    for split in ("training", "validation"):
        cases = LazyGroupFlowCases(args.data, split)
        by_shard = {}
        for shard, index in cases.data.indices:
            by_shard.setdefault(shard, []).append(index)
        xs, ys, groups, sources = [], [], [], []
        for shard, available in by_shard.items():
            count = min(args.per_shard if split == "training" else 4, len(available))
            indices = np.asarray(available)[np.linspace(0, len(available) - 1, count).astype(int)]
            for index in indices:
                inputs, _ = cases.solve_inputs(shard, int(index))
                problem = ProblemInput.from_solve(*inputs)
                metrics = cases.data.shards[shard][6][index].reshape(-1)
                total = problem.b2b_connectivity[:, 2].sum() + problem.p2b_connectivity[:, 2].sum()
                total = total if total > 0 else 1.
                area = problem.area_targets.sum()
                xs.append(reference_features(problem))
                ys.append(np.log([max(float(metrics[-2] + metrics[-1]), 1e-6) / (np.sqrt(area) * total),
                                  max(float(metrics[0]), 1e-6) / area]))
                digest = cases.data.records[shard]["sha256"]
                groups.append(digest)
                sources.append((digest, int(index)))
            if (shard + 1) % 50 == 0:
                print(json.dumps(dict(split=split, shards=shard + 1, samples=len(xs))), flush=True)
        all_data[split] = np.asarray(xs), np.asarray(ys), np.asarray(groups)
        selections[split], audits[split] = sources, cases.source
    x, y, groups = all_data["training"]
    metadata = dict(role="reference", training_split="training", target="log_reference_over_input_scale/v1",
                    training_rows=len(y), source=audits["training"],
                    training_selection_sha256=__import__("hashlib").sha256(json.dumps(selections["training"]).encode()).hexdigest(),
                    source_sha256={p.name: sha256(p) for p in sorted(VERSION.glob("*.py"))})
    model, selection = grouped_fit(x, y, groups, REFERENCE_FEATURES, metadata)
    metrics = {}
    for split, (x, y, _) in all_data.items():
        prediction = model.predict(x)
        metrics[split] = dict(rows=len(y), log_rmse=np.sqrt(((prediction - y) ** 2).mean(axis=0)).tolist(),
                              mean_absolute_relative_error=np.mean(np.abs(np.exp(prediction - y) - 1), axis=0).tolist(),
                              old_input_reference_log_rmse=np.sqrt((y ** 2).mean(axis=0)).tolist(),
                              constant_training_log_rmse=np.sqrt(((model.intercept - y) ** 2).mean(axis=0)).tolist())
    model.save(args.output)
    report = dict(model=str(args.output), model_sha256=sha256(args.output), features=REFERENCE_FEATURES,
                  metadata=metadata, training_selection=selection, evaluation=metrics, sources=audits,
                  selections=selections)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(dict(model_sha256=report["model_sha256"], evaluation=metrics, selection=selection)), flush=True)


if __name__ == "__main__":
    main()
