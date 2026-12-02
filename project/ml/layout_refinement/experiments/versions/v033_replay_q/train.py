"""Train candidate Q values from replay trajectories."""

import argparse
import json
from pathlib import Path

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    PROJECT,
)
from project.scripts.experiment_store import sha256

from .q_model import CandidateQ, evaluate_q, load_transitions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, nargs="+", required=True)
    parser.add_argument("--validation", type=Path, nargs="+", required=True)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--discount", type=float, default=.95)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--target-sync", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output path inside project/")
    if args.hidden < 4 or args.epochs < 1 or args.batch_size < 1:
        parser.error("invalid candidate Q configuration")
    training = [
        row
        for path in args.training
        for row in load_transitions(path)
    ]
    validation = [
        row
        for path in args.validation
        for row in load_transitions(path)
    ]
    model = CandidateQ.fit(
        training,
        validation,
        hidden=args.hidden,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        discount=args.discount,
        batch_size=args.batch_size,
        target_sync=args.target_sync,
        seed=args.seed,
    )
    model.metadata.update(
        training_sha256=[sha256(path) for path in args.training],
        validation_sha256=[sha256(path) for path in args.validation],
        training_transitions=len(training),
        validation_transitions=len(validation),
        hidden=args.hidden,
        seed=args.seed,
        groupflow_used=False,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    report = dict(
        checkpoint_sha256=sha256(output),
        training_metrics=evaluate_q(
            model.network,
            training,
            model.mean,
            model.scale,
        ),
        metadata=model.metadata,
    )
    (output.with_suffix(".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "best_epoch": model.metadata["best_epoch"],
                "best_reward": model.metadata["best_reward"],
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
