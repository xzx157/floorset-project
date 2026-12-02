"""Train the existing v032 ContextRanker with final A geometry labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from project.scripts.experiment_store import save_json, sha256

from ..v020_reference_graph_ppo.cases import DATA_ROOT, PROJECT
from ..v052_legalize_topology_geometry_ab.pipeline import TransformerLegalizer
from ..v032_context_ranker.ranker import ContextRanker
from ..v049_axis_slack_q.cases import SCALES
from .collection import CollectionConfig, actor_policy, collect, load_groups, save_groups


def ensemble_cost(group, scores, raw_slots=5):
    raw_order = np.argsort(group["raw_costs"], kind="stable")
    chosen = list(raw_order[:raw_slots])
    neural_slots = 6 - len(chosen)
    for index in np.argsort(-scores, kind="stable"):
        if int(index) not in chosen:
            chosen.append(int(index))
            neural_slots -= 1
        if neural_slots <= 0:
            break
    return min([group["root_cost"], *(float(group["costs"][index]) for index in chosen)])


def end_to_end(groups, policy, ranker):
    rows = []
    for group in groups:
        matrices = ranker.evaluate([group], policy)
        # ContextRanker.evaluate returns metrics only. Recompute scores through the shared schema.
        from ..v029_tail_supervision.tail_value import group_features
        scores = ranker.score(group_features(group, policy))
        raw_best = float(group["costs"][int(np.argmin(group["raw_costs"]))])
        rows.append(dict(
            group=group["group"],
            blocks=group["blocks"],
            direct=float(group["root_cost"]),
            raw_best=raw_best,
            context1=ensemble_cost(group, scores, 5),
            context2=ensemble_cost(group, scores, 4),
            oracle=min([group["root_cost"], *group["costs"].tolist()]),
            offline=matrices,
        ))
    from ..v020_reference_graph_ppo.runtime import score_total
    summary = {}
    for name in ("direct", "raw_best", "context1", "context2", "oracle"):
        summary[name] = dict(
            weighted_cost=score_total(
                [{"blocks": row["blocks"], "value": row[name]} for row in rows],
                "value",
            ),
            mean_cost=float(np.mean([row[name] for row in rows])),
        )
        if name != "direct":
            delta = np.asarray([row[name] - row["direct"] for row in rows])
            summary[name]["wins_ties_losses_vs_direct"] = [
                int((delta < -1e-8).sum()),
                int((abs(delta) <= 1e-8).sum()),
                int((delta > 1e-8).sum()),
            ]
    return dict(summary=summary, rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--train-per-scale", type=int, default=2)
    parser.add_argument("--validation-per-scale", type=int, default=2)
    parser.add_argument("--basket-size", type=int, default=12)
    parser.add_argument("--raw-guard", type=int, default=6)
    parser.add_argument("--fast-scores", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2026112520)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if (min(args.train_per_scale, args.validation_per_scale, args.basket_size,
             args.raw_guard, args.epochs) < 1
            or args.raw_guard > args.basket_size
            or output.exists() or not output.is_relative_to(PROJECT)):
        parser.error("choose positive counts, raw_guard <= basket_size, and a new output")
    torch.set_num_threads(2)
    config = CollectionConfig(
        basket_size=args.basket_size,
        raw_guard=args.raw_guard,
        fast_scores=args.fast_scores,
    )
    if args.dataset is None:
        transformer = TransformerLegalizer()
        training, training_records, train_split, policy, parent_sha = collect(
            args.data, "training", args.scales, args.train_per_scale, args.seed,
            transformer=transformer, config=config,
        )
        validation, validation_records, validation_split, _, _ = collect(
            args.data, "validation", args.scales, args.validation_per_scale, args.seed + 1,
            transformer=transformer, config=config,
        )
    else:
        training = load_groups(args.dataset / "training_groups.npz")
        validation = load_groups(args.dataset / "validation_groups.npz")
        training_records, validation_records = [], []
        policy, parent_sha = actor_policy()
        from project.ml.initial_placement.transformer_dataset import LayoutDataset
        train_split = LayoutDataset(args.data, "training", preload=False).split_audit_sha256
        validation_split = LayoutDataset(args.data, "validation", preload=False).split_audit_sha256
    model = ContextRanker.fit(
        training,
        validation,
        policy,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    model.metadata.update(
        training_groups=len(training),
        validation_groups=len(validation),
        target="final_A_official_R1_cost",
        parent_sha256=parent_sha,
        groupflow_used=False,
    )
    output.mkdir(parents=True)
    model.save(output / "context_a_ranker.pt")
    save_groups(output / "training_groups.npz", training)
    save_groups(output / "validation_groups.npz", validation)
    report = dict(
        training_groups=len(training),
        training_candidates=sum(len(group["costs"]) for group in training),
        validation_groups=len(validation),
        validation_candidates=sum(len(group["costs"]) for group in validation),
        train_split_audit_sha256=train_split,
        validation_split_audit_sha256=validation_split,
        training_cases=training_records,
        validation_cases=validation_records,
        model_metadata=model.metadata,
        offline_validation=model.evaluate(validation, policy),
        end_to_end_validation=end_to_end(validation, policy, model),
        checkpoint_sha256=sha256(output / "context_a_ranker.pt"),
    )
    save_json(output / "summary.json", report)
    print(json.dumps({
        "training_groups": report["training_groups"],
        "training_candidates": report["training_candidates"],
        "validation_groups": report["validation_groups"],
        "offline_validation": report["offline_validation"],
        "end_to_end": report["end_to_end_validation"]["summary"],
    }), flush=True)


if __name__ == "__main__":
    main()
