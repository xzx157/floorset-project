"""Train a context-aware neural candidate ranker."""

import argparse
import json
from pathlib import Path

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    PROJECT,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
)
from project.ml.layout_refinement.experiments.versions.v029_tail_supervision.tail_ranking import (
    load_tail_groups,
)
from project.scripts.experiment_store import sha256

from .ranker import ContextRanker


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, nargs="+", required=True)
    parser.add_argument("--validation", type=Path, nargs="+", required=True)
    parser.add_argument("--base-actor", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=.2)
    parser.add_argument("--hard-weight", type=float, default=2.)
    parser.add_argument("--tail-weight", type=float, default=3.)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output path inside project/")
    if args.hidden < 4 or args.epochs < 1 or args.learning_rate <= 0:
        parser.error("hidden width, epochs and learning rate are invalid")
    training = load_tail_groups(args.training)
    validation = load_tail_groups(args.validation)
    policy = Policy.load(args.base_actor)
    if policy.metadata.get("groupflow_used") is not False:
        raise ValueError("context ranker requires a reference-only base Actor")
    model = ContextRanker.fit(
        training,
        validation,
        policy,
        hidden=args.hidden,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        temperature=args.temperature,
        hard_weight=args.hard_weight,
        tail_weight=args.tail_weight,
        seed=args.seed,
    )
    model.metadata.update(
        training_labels_sha256=[sha256(path) for path in args.training],
        validation_labels_sha256=[sha256(path) for path in args.validation],
        base_actor_sha256=sha256(args.base_actor),
        training_groups=len(training),
        validation_groups=len(validation),
        hidden=args.hidden,
        seed=args.seed,
        groupflow_used=False,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    report = dict(
        checkpoint_sha256=sha256(output),
        training=model.evaluate(training, policy),
        metadata=model.metadata,
    )
    (output.with_suffix(".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["metadata"]["history"][-1], allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
