"""Collect quantile-spread post-sizing labels from raw graph caches."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    DATA_ROOT,
    DEFAULT_PERTURB_STEPS,
    PROJECT,
    REFERENCE_MODEL,
    ReferenceGraphCases,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    load_reference_model,
)
from project.ml.layout_refinement.experiments.versions.v023_rank_supervised_actor_ppo.labels import (
    make_base_policy,
)
from project.scripts.experiment_store import sha256

from .tail_data import collect_case


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), required=True)
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=2)
    parser.add_argument("--basket-size", type=int, default=32)
    parser.add_argument("--fast-scores", type=int, default=256)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--lp-trials", type=int, default=4)
    parser.add_argument("--geometry-seconds", type=float, default=60.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--proposal-seed", type=int, default=20261127)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    if min(args.per_scale, args.basket_size, args.fast_scores, args.proposals, args.lp_trials) < 1:
        parser.error("collection counts must be positive")
    output.mkdir(parents=True)
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    policy, parent_sha256 = make_base_policy()
    reference_model = load_reference_model(args.reference_model)
    rows, skipped, started = [], {}, time.perf_counter()
    for position in range(len(cases)):
        try:
            case = cases.case_at(position, np.random.default_rng(args.seed + position))
        except RejectedCase as exc:
            skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
            continue
        labelled, initial, graph = collect_case(
            case,
            policy,
            reference_model,
            basket_size=args.basket_size,
            fast_scores=args.fast_scores,
            proposals=args.proposals,
            lp_limit=args.lp_trials,
            geometry_seconds=args.geometry_seconds,
            per_call_seconds=args.per_lp_seconds,
            seed=args.seed + position,
            proposal_seed=args.proposal_seed + case.blocks * 1009,
        )
        rows.extend(labelled)
        print(
            json.dumps(
                {
                    "group": case.group,
                    "blocks": case.blocks,
                    "labels": len(labelled),
                    "initial_feasible": initial["layout"] is not None,
                    "cache_sizes": sorted({row["cache_size"] for row in labelled}),
                    "graph": graph,
                }
            ),
            flush=True,
        )
    if not rows:
        raise RuntimeError("no tail labels collected")
    with (output / "labels.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    summary = dict(
        split=args.split,
        groupflow_used=False,
        source="raw_cache_tail",
        labels=len(rows),
        groups=len({row["group"] for row in rows}),
        lp_calls=sum(row["lp_calls"] for row in rows),
        labels_sha256=sha256(output / "labels.jsonl"),
        reference_model_sha256=sha256(args.reference_model),
        base_actor_sha256=parent_sha256,
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
