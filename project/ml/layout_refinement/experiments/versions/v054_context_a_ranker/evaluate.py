"""Evaluate the frozen reused ContextRanker on a fresh A-labelled holdout."""

import argparse
import json
from pathlib import Path

import torch

from project.scripts.experiment_store import save_json, sha256

from ..v020_reference_graph_ppo.cases import DATA_ROOT, PROJECT
from ..v032_context_ranker.ranker import ContextRanker
from ..v049_axis_slack_q.cases import SCALES
from ..v052_legalize_topology_geometry_ab.pipeline import TransformerLegalizer
from .collection import CollectionConfig, actor_policy, collect
from .train import end_to_end


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--split", choices=("training", "validation"), default="training")
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=2)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if args.per_scale < 1 or output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose positive samples and a new output inside project/")

    torch.set_num_threads(2)
    ranker = ContextRanker.load(args.model)
    policy, parent_sha256 = actor_policy()
    transformer = TransformerLegalizer()
    groups, records, split_audit, _, _ = collect(
        args.data,
        args.split,
        args.scales,
        args.per_scale,
        args.seed,
        transformer=transformer,
        config=CollectionConfig(),
    )
    results = end_to_end(groups, policy, ranker)
    report = dict(
        split=args.split,
        seed=args.seed,
        cases=len(groups),
        candidates=sum(len(group["costs"]) for group in groups),
        split_audit_sha256=split_audit,
        model_sha256=sha256(args.model),
        parent_sha256=parent_sha256,
        case_records=records,
        offline=ranker.evaluate(groups, policy),
        end_to_end=results,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps({
        "cases": report["cases"],
        "candidates": report["candidates"],
        "offline": report["offline"],
        "end_to_end": results["summary"],
    }), flush=True)


if __name__ == "__main__":
    main()
