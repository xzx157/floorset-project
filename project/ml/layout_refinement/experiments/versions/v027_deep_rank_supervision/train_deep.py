"""Train cross-menu quality ranker on shallow plus deep labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import PROJECT
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import Policy
from project.ml.layout_refinement.experiments.versions.v023_rank_supervised_actor_ppo.ranking import RankingTrainer
from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.cross_ranking import evaluate_groups
from project.scripts.experiment_store import sha256


def load_combined(paths):
    groups = {}
    seen = set()
    for path in paths:
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = (
                    row["group"],
                    row["parent"],
                    tuple(row["features"]),
                    row["raw_cost"],
                    row["post_sizing_cost"],
                )
                if key in seen:
                    continue
                seen.add(key)
                value = groups.setdefault(
                    row["group"],
                    dict(
                        group=row["group"],
                        menu_id="deep:" + row["group"],
                        blocks=int(row["blocks"]),
                        features=[],
                        costs=[],
                        menu_ids=[],
                    ),
                )
                value["features"].append(row["features"])
                value["costs"].append(row["post_sizing_cost"])
                value["menu_ids"].append(row["menu_id"])
    result = []
    for value in groups.values():
        value["features"] = np.asarray(value["features"], dtype=np.float64)
        value["costs"] = np.asarray(value["costs"], dtype=np.float64)
        if len(value["costs"]) >= 2:
            result.append(value)
    if not result:
        raise ValueError("no combined cross-menu groups")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, nargs="+", required=True)
    parser.add_argument("--validation", type=Path, nargs="+", required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--mode", choices=("pairwise", "listwise", "both"), default="both")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--temperature", type=float, default=.2)
    parser.add_argument("--scale-weighting", choices=("uniform", "score"), default="uniform")
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    output.mkdir(parents=True)
    training = load_combined(args.training)
    validation = load_combined(args.validation)
    policy = Policy.load(args.base)
    if policy.metadata.get("groupflow_used") is not False:
        raise ValueError("deep supervision requires a reference-only base Actor")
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
        training_version="v027_deep_rank_supervision",
        actor_training="deep_cross_menu_post_sizing_ranking",
        groupflow_used=False,
        base_sha256=sha256(args.base),
        training_labels_sha256=[sha256(path) for path in args.training],
        validation_labels_sha256=[sha256(path) for path in args.validation],
        training_groups=len(training),
        validation_groups=len(validation),
        ranking_mode=args.mode,
        scale_weighting=args.scale_weighting,
        temperature=args.temperature,
        seed=args.seed,
    )
    history = []
    best_score, best_epoch, best_path = float("inf"), 0, None
    for epoch in range(1, args.epochs + 1):
        loss = trainer.epoch(training)
        metrics = evaluate_groups(policy, validation)
        score = metrics["weighted_top1_regret"] + (1. - metrics["pairwise_accuracy"])
        history.append(dict(epoch=epoch, loss=loss, validation=metrics, score=score))
        if np.isfinite(score) and score < best_score:
            best_score, best_epoch = float(score), epoch
            best_path = output / f"epoch_{epoch:03d}.npz"
            policy.save(best_path, dict(metadata, epoch=epoch, history=history))
        if epoch % 20 == 0 or epoch == 1:
            print(json.dumps(history[-1], allow_nan=False), flush=True)
    if not best_epoch:
        raise RuntimeError("deep rank training produced no finite score")
    selected = Policy.load(best_path)
    selected.save(output / "final.npz", dict(metadata, epoch=best_epoch, history=history))
    report = dict(
        metadata=dict(metadata, best_epoch=best_epoch, best_score=best_score),
        training=evaluate_groups(selected, training),
        validation=evaluate_groups(selected, validation),
        history=history,
        checkpoint_sha256=sha256(output / "final.npz"),
    )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(report["validation"], best_epoch=best_epoch)), flush=True)


if __name__ == "__main__":
    main()
