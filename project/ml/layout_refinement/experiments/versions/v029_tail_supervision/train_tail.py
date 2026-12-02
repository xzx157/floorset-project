"""Train a cross-cache ranker with quantile-tail and hard-negative labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    PROJECT,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
)
from project.scripts.experiment_store import sha256

from .tail_ranking import TailRankingTrainer, evaluate_tail_groups, load_tail_groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, nargs="+", required=True)
    parser.add_argument("--validation", type=Path, nargs="+", required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--mode", choices=("pairwise", "listwise", "both"), default="pairwise")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=.2)
    parser.add_argument("--hard-weight", type=float, default=3.)
    parser.add_argument("--tail-weight", type=float, default=4.)
    parser.add_argument("--tail-start", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    if (
        args.epochs < 1
        or args.learning_rate <= 0
        or args.temperature <= 0
        or args.hard_weight < 0
        or args.tail_weight < 0
        or args.tail_start < 0
    ):
        parser.error("training hyperparameters are invalid")
    output.mkdir(parents=True)
    training = load_tail_groups(args.training)
    validation = load_tail_groups(args.validation)
    policy = Policy.load(args.base)
    if policy.metadata.get("groupflow_used") is not False:
        raise ValueError("tail supervision requires a reference-only base Actor")
    trainer = TailRankingTrainer(
        policy,
        mode=args.mode,
        rate=args.learning_rate,
        temperature=args.temperature,
        seed=args.seed,
        hard_weight=args.hard_weight,
        tail_weight=args.tail_weight,
        tail_start=args.tail_start,
    )
    metadata = dict(
        policy.metadata,
        training_version="v029_tail_supervision",
        actor_training="raw_cache_tail_weighted_pairwise",
        groupflow_used=False,
        base_sha256=sha256(args.base),
        training_labels_sha256=[sha256(path) for path in args.training],
        validation_labels_sha256=[sha256(path) for path in args.validation],
        training_groups=len(training),
        validation_groups=len(validation),
        mode=args.mode,
        learning_rate=args.learning_rate,
        temperature=args.temperature,
        hard_weight=args.hard_weight,
        tail_weight=args.tail_weight,
        tail_start=args.tail_start,
        seed=args.seed,
    )
    history = []
    best_score, best_epoch, best_path = float("inf"), 0, None
    for epoch in range(1, args.epochs + 1):
        loss = trainer.epoch(training)
        metrics = evaluate_tail_groups(policy, validation)
        score = (
            metrics["weighted_top1_regret"]
            + (1. - metrics["pairwise_accuracy"])
            + .25 * (1. - metrics["top6_recall"])
        )
        history.append(dict(epoch=epoch, loss=loss, validation=metrics, score=score))
        if np.isfinite(score) and score < best_score:
            best_score, best_epoch = float(score), epoch
            best_path = output / f"epoch_{epoch:03d}.npz"
            policy.save(best_path, dict(metadata, epoch=epoch))
        if epoch % 20 == 0 or epoch == 1:
            print(json.dumps(history[-1], allow_nan=False), flush=True)
    if not best_epoch:
        raise RuntimeError("tail rank training produced no finite score")
    selected = Policy.load(best_path)
    selected.save(output / "final.npz", dict(metadata, epoch=best_epoch))
    report = dict(
        metadata=dict(metadata, best_epoch=best_epoch, best_score=best_score),
        training=evaluate_tail_groups(selected, training),
        validation=evaluate_tail_groups(selected, validation),
        history=history,
        checkpoint_sha256=sha256(output / "final.npz"),
    )
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(dict(report["validation"], best_epoch=best_epoch), allow_nan=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
