"""Evaluate a frozen topology ranker on a fresh internal-validation sample."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from project.scripts.experiment_store import save_json, sha256

from ..v020_reference_graph_ppo.cases import DATA_ROOT, PROJECT
from ..v049_axis_slack_q.cases import SCALES
from ..v052_legalize_topology_geometry_ab.pipeline import TopologyConfig, TransformerLegalizer
from .collection import CollectionConfig, collect
from .ranker import TopologyRanker, evaluate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=2)
    parser.add_argument("--pool-size", type=int, default=12)
    parser.add_argument("--raw-top", type=int, default=8)
    parser.add_argument("--topology-seconds", type=float, default=.5)
    parser.add_argument("--polish-factor", type=float, default=.0004)
    parser.add_argument("--shape-factor", type=float, default=.0015)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if (args.per_scale < 1 or args.raw_top > args.pool_size
            or output.exists() or not output.is_relative_to(PROJECT)
            or not args.model.is_file()):
        parser.error("choose positive counts, existing model, and a new output inside project/")

    torch.set_num_threads(2)
    model, metadata = TopologyRanker.load(args.model)
    transformer = TransformerLegalizer()
    topology = TopologyConfig(max_seconds=args.topology_seconds, seed=args.seed)
    collection = CollectionConfig(pool_size=args.pool_size, raw_top=args.raw_top)
    groups, records, split_audit = collect(
        args.data,
        args.split,
        args.scales,
        args.per_scale,
        args.seed,
        transformer=transformer,
        topology_config=topology,
        collection_config=collection,
        polish_budget_factor=args.polish_factor,
        shape_budget_factor=args.shape_factor,
    )
    results = evaluate(model, groups)
    report = dict(
        cases=len(groups),
        candidates=sum(len(group.costs) for group in groups),
        split=args.split,
        seed=args.seed,
        split_audit_sha256=split_audit,
        topology_config=asdict(topology),
        collection_config=asdict(collection),
        geometry_a_budget={
            "polish_factor": args.polish_factor,
            "shape_factor": args.shape_factor,
        },
        model_sha256=sha256(args.model),
        model_metadata=metadata,
        case_records=records,
        results=results,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps({
        "cases": report["cases"],
        "candidates": report["candidates"],
        "metrics": results["metrics"],
        "summary": results["summary"],
    }), flush=True)


if __name__ == "__main__":
    main()
