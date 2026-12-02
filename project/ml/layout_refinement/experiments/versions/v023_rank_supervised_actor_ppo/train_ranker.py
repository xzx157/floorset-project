"""Train a v3 Actor with actual post-sizing pairwise/listwise labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import PROJECT
from project.scripts.experiment_store import sha256

from .labels import make_base_policy
from .ranking import RankingTrainer, evaluate_rankings, load_menus


def load_base(path):
    if path is None:
        policy, digest = make_base_policy()
        return policy, digest
    policy = Policy.load(path)
    if policy.metadata.get("groupflow_used") is not False:
        raise ValueError("rank supervision requires a reference-only base Actor")
    return policy, sha256(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--mode", choices=("pairwise", "listwise", "both"), default="both")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=.2)
    parser.add_argument("--scale-weighting", choices=("uniform", "score"), default="uniform")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    if args.epochs < 1 or args.learning_rate <= 0 or args.temperature <= 0:
        parser.error("epochs, learning rate, and temperature must be positive")
    output.mkdir(parents=True)
    training_menus = load_menus(args.training)
    validation_menus = load_menus(args.validation)
    policy, base_sha256 = load_base(args.base)
    trainer = RankingTrainer(
        policy,
        mode=args.mode,
        rate=args.learning_rate,
        temperature=args.temperature,
        seed=args.seed,
        scale_weighting=args.scale_weighting,
    )
    metadata = dict(
        policy.metadata,
        training_version="v023_rank_supervised_actor_ppo",
        actor_training="post_sizing_pairwise_listwise",
        ranking_mode=args.mode,
        groupflow_used=False,
        base_sha256=base_sha256,
        training_labels_sha256=sha256(args.training),
        validation_labels_sha256=sha256(args.validation),
        training_menus=len(training_menus),
        validation_menus=len(validation_menus),
        learning_rate=args.learning_rate,
        temperature=args.temperature,
        scale_weighting=args.scale_weighting,
        seed=args.seed,
    )
    history = []
    best_score, best_epoch, best_path = float("inf"), 0, None
    for epoch in range(1, args.epochs + 1):
        loss = trainer.epoch(training_menus)
        validation = evaluate_rankings(policy, validation_menus)
        score = validation["weighted_top1_regret"] + (1. - validation["pairwise_accuracy"])
        history.append(dict(epoch=epoch, loss=loss, validation=validation, score=score))
        if np.isfinite(score) and score < best_score:
            best_score, best_epoch = float(score), epoch
            best_path = output / f"epoch_{epoch:03d}.npz"
            policy.save(best_path, dict(metadata, epoch=epoch, history=history))
        if epoch % 10 == 0 or epoch == 1:
            print(json.dumps(history[-1], allow_nan=False), flush=True)
    if not best_epoch:
        raise RuntimeError("ranking training produced no finite validation score")
    selected = Policy.load(best_path)
    selected.save(output / "final.npz", dict(metadata, epoch=best_epoch, history=history))
    report = dict(
        metadata=dict(metadata, best_epoch=best_epoch, best_score=best_score),
        checkpoint_sha256=sha256(output / "final.npz"),
        training=evaluate_rankings(selected, training_menus),
        validation=evaluate_rankings(selected, validation_menus),
        history=history,
    )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(report["validation"], best_epoch=best_epoch)), flush=True)


if __name__ == "__main__":
    main()
