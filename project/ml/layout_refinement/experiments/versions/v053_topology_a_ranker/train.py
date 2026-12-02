"""Collect topology candidates, label them with A geometry cost, and train a ranker."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from project.scripts.experiment_store import save_json, sha256
from project.ml.initial_placement.transformer_dataset import LayoutDataset

from ..v020_reference_graph_ppo.cases import DATA_ROOT, PROJECT
from ..v049_axis_slack_q.cases import SCALES
from ..v052_legalize_topology_geometry_ab.pipeline import (
    STAGE_ONE_CHECKPOINT,
    TopologyConfig,
    TransformerLegalizer,
)
from .collection import FEATURE_NAMES, CollectionConfig, collect, load_saved_groups
from .ranker import TrainConfig, evaluate, fit


def save_groups(path, groups):
    offsets = np.cumsum([0] + [len(group.costs) for group in groups])
    np.savez_compressed(
        path,
        features=np.concatenate([group.features for group in groups]),
        costs=np.concatenate([group.costs for group in groups]),
        raw_costs=np.concatenate([group.raw_costs for group in groups]),
        offsets=offsets,
        root_indices=np.asarray([group.root_index for group in groups], dtype=np.int64),
        blocks=np.asarray([group.blocks for group in groups], dtype=np.int64),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--train-per-scale", type=int, default=2)
    parser.add_argument("--validation-per-scale", type=int, default=2)
    parser.add_argument("--pool-size", type=int, default=12)
    parser.add_argument("--raw-top", type=int, default=8)
    parser.add_argument("--topology-seconds", type=float, default=.5)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--polish-factor", type=float, default=.0008)
    parser.add_argument("--shape-factor", type=float, default=.006)
    parser.add_argument("--seed", type=int, default=2026112513)
    parser.add_argument("--dataset", type=Path,
                        help="Reuse training_candidates.npz and validation_candidates.npz from a prior run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if (min(args.train_per_scale, args.validation_per_scale, args.pool_size,
             args.raw_top, args.epochs) < 1
            or args.raw_top > args.pool_size
            or output.exists()
            or not output.is_relative_to(PROJECT)):
        parser.error("choose positive counts, raw_top <= pool_size, and a new output")
    if args.dataset is not None and not args.dataset.is_dir():
        parser.error("--dataset must name an existing run directory")

    torch.set_num_threads(2)
    topology = TopologyConfig(max_seconds=args.topology_seconds, seed=args.seed)
    collection = CollectionConfig(pool_size=args.pool_size, raw_top=args.raw_top)
    if args.dataset is None:
        transformer = TransformerLegalizer()
        common = dict(
            transformer=transformer,
            topology_config=topology,
            collection_config=collection,
            polish_budget_factor=args.polish_factor,
            shape_budget_factor=args.shape_factor,
        )
        print("collect training topology labels", flush=True)
        training, training_records, train_split = collect(
            args.data,
            "training",
            args.scales,
            args.train_per_scale,
            args.seed,
            **common,
        )
        print("collect validation topology labels", flush=True)
        validation, validation_records, validation_split = collect(
            args.data,
            "validation",
            args.scales,
            args.validation_per_scale,
            args.seed + 1,
            **common,
        )
    else:
        training = load_saved_groups(args.dataset / "training_candidates.npz")
        validation = load_saved_groups(args.dataset / "validation_candidates.npz")
        training_records, validation_records = [], []
        train_split = LayoutDataset(args.data, "training", preload=False).split_audit_sha256
        validation_split = LayoutDataset(args.data, "validation", preload=False).split_audit_sha256
    config = TrainConfig(epochs=args.epochs, learning_rate=args.learning_rate, seed=args.seed)
    model, history = fit(training, config)
    results = evaluate(model, validation)
    output.mkdir(parents=True)
    model.save(output / "topology_ranker.pt", {
        "feature_names": FEATURE_NAMES,
        "train_config": asdict(config),
        "topology_config": asdict(topology),
        "collection_config": asdict(collection),
        "parents": {
            "stage_one_sha256": sha256(STAGE_ONE_CHECKPOINT),
        },
        "training_groups": len(training),
        "training_candidates": sum(len(group.costs) for group in training),
        "validation_groups": len(validation),
        "validation_candidates": sum(len(group.costs) for group in validation),
    })
    save_groups(output / "training_candidates.npz", training)
    save_groups(output / "validation_candidates.npz", validation)
    report = dict(
        training_groups=len(training),
        training_candidates=sum(len(group.costs) for group in training),
        validation_groups=len(validation),
        validation_candidates=sum(len(group.costs) for group in validation),
        train_split_audit_sha256=train_split,
        validation_split_audit_sha256=validation_split,
        training_cases=training_records,
        validation_cases=validation_records,
        train_config=asdict(config),
        topology_config=asdict(topology),
        collection_config=asdict(collection),
        geometry_a_budget={
            "polish_factor": args.polish_factor,
            "shape_factor": args.shape_factor,
        },
        history=history,
        results=results,
        checkpoint_sha256=sha256(output / "topology_ranker.pt"),
    )
    save_json(output / "summary.json", report)
    print(json.dumps({
        "training_groups": report["training_groups"],
        "training_candidates": report["training_candidates"],
        "validation_groups": report["validation_groups"],
        "validation_candidates": report["validation_candidates"],
        "metrics": results["metrics"],
        "summary": results["summary"],
    }), flush=True)


if __name__ == "__main__":
    main()
