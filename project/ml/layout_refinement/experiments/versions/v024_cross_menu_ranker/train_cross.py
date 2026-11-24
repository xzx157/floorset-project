"""Train a v3 Actor to rank candidates across menus of the same case."""

import argparse
import json
from pathlib import Path

import numpy as np

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import PROJECT
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import Policy
from project.ml.layout_refinement.experiments.versions.v023_rank_supervised_actor_ppo.labels import make_base_policy
from project.scripts.experiment_store import sha256

from .cross_ranking import RankingTrainer, evaluate_groups, load_groups


def load_base(path):
    if path is None:
        policy, digest = make_base_policy()
        return policy, digest
    policy = Policy.load(path)
    if policy.metadata.get("groupflow_used") is not False:
        raise ValueError("cross-menu ranking requires a reference-only base Actor")
    return policy, sha256(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--mode", choices=("pairwise", "listwise", "both"), default="pairwise")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=.2)
    parser.add_argument("--scale-weighting", choices=("uniform", "score"), default="score")
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    output.mkdir(parents=True)
    training = load_groups(args.training)
    validation = load_groups(args.validation)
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
        training_version="v024_cross_menu_ranker",
        actor_training="cross_menu_post_sizing_ranking",
        ranking_mode=args.mode,
        groupflow_used=False,
        base_sha256=base_sha256,
        training_labels_sha256=sha256(args.training),
        validation_labels_sha256=sha256(args.validation),
        training_groups=len(training),
        validation_groups=len(validation),
        scale_weighting=args.scale_weighting,
        temperature=args.temperature,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    history = []
    best_score, best_epoch, best_path = float("inf"), 0, None
    for epoch in range(1, args.epochs + 1):
        loss = trainer.epoch(training)
        validation_metrics = evaluate_groups(policy, validation)
        score = validation_metrics["weighted_top1_regret"] + (1. - validation_metrics["pairwise_accuracy"])
        history.append(dict(epoch=epoch, loss=loss, validation=validation_metrics, score=score))
        if np.isfinite(score) and score < best_score:
            best_score, best_epoch = float(score), epoch
            best_path = output / f"epoch_{epoch:03d}.npz"
            policy.save(best_path, dict(metadata, epoch=epoch, history=history))
        if epoch % 10 == 0 or epoch == 1:
            print(json.dumps(history[-1], allow_nan=False), flush=True)
    if not best_epoch:
        raise RuntimeError("cross-menu training produced no finite validation score")
    selected = Policy.load(best_path)
    selected.save(output / "final.npz", dict(metadata, epoch=best_epoch, history=history))
    report = dict(
        metadata=dict(metadata, best_epoch=best_epoch, best_score=best_score),
        checkpoint_sha256=sha256(output / "final.npz"),
        training=evaluate_groups(selected, training),
        validation=evaluate_groups(selected, validation),
        history=history,
    )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(report["validation"], best_epoch=best_epoch)), flush=True)


if __name__ == "__main__":
    main()
