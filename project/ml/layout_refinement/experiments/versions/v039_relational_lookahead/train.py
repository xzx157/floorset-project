"""Train the relational Monte-Carlo lookahead Q ensemble."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import PROJECT
from project.scripts.experiment_store import sha256

from .features import FEATURE_NAMES
from .q_model import LookaheadQ, load_rows


def _gain_over_raw(rows):
    raw_index = FEATURE_NAMES.index("menu_raw_rank_fraction")
    result = []
    for original in rows:
        row = copy.deepcopy(original)
        features = np.asarray(row["features"], dtype=float)
        baseline_index = int(np.argmin(features[:, raw_index]))
        baseline = float(row["menu_targets"][baseline_index])
        row["menu_targets"] = [
            float(value) - baseline for value in row["menu_targets"]
        ]
        row["target"] = float(row["menu_targets"][int(row["chosen"])])
        result.append(row)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--ensemble", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--ranking-weight", type=float, default=.15)
    parser.add_argument(
        "--role",
        default="relational_future_raw_q",
        choices=("relational_future_raw_q", "relational_post_sizing_q"),
    )
    parser.add_argument(
        "--target-mode",
        choices=("absolute", "gain-over-raw"),
        default="absolute",
    )
    parser.add_argument("--seed", type=int, default=20261250)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new checkpoint path inside project/")
    training = load_rows(args.train)
    validation = load_rows(args.validation)
    if args.target_mode == "gain-over-raw":
        training = _gain_over_raw(training)
        validation = _gain_over_raw(validation)
    model = LookaheadQ.fit(
        training,
        validation,
        hidden=args.hidden,
        ensemble=args.ensemble,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        ranking_weight=args.ranking_weight,
        seed=args.seed,
    )
    model.metadata["source"] = dict(
        training=args.train.resolve().relative_to(PROJECT).as_posix(),
        validation=args.validation.resolve().relative_to(PROJECT).as_posix(),
        training_sha256=sha256(args.train),
        validation_sha256=sha256(args.validation),
    )
    model.metadata["role"] = args.role
    model.metadata["target_mode"] = args.target_mode
    model.save(output)
    report = dict(
        checkpoint=output.relative_to(PROJECT).as_posix(),
        checkpoint_sha256=sha256(output),
        metadata=model.metadata,
    )
    report_path = output.with_suffix(".json")
    if report_path.exists():
        raise ValueError("refusing to overwrite Q training report")
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
