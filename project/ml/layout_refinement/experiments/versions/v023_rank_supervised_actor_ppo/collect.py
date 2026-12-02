"""Collect pairwise/listwise training labels from reference-perturbed menus."""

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
from project.scripts.experiment_store import sha256

from .labels import collect_case, make_base_policy, make_guide


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), required=True)
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=2)
    parser.add_argument("--menus", type=int, default=2)
    parser.add_argument("--labels-per-menu", type=int, default=12)
    parser.add_argument("--candidate-pool", type=int, default=64)
    parser.add_argument("--lp-trials", type=int, default=4)
    parser.add_argument("--geometry-seconds", type=float, default=60.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    if min(args.per_scale, args.menus, args.labels_per_menu, args.candidate_pool, args.lp_trials) < 1:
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
    guide = make_guide(policy, reference_model)
    guide.annealing = guide.annealing.__class__(
        proposals=32,
        lp_trials=args.lp_trials,
    )
    config = dict(
        source="reference_perturbed",
        split=args.split,
        groupflow_used=False,
        data_source=cases.source,
        reference_model_sha256=sha256(args.reference_model),
        base_actor_sha256=parent_sha256,
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    )
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    started = time.perf_counter()
    rows, skipped, menus = [], {}, set()
    for position in range(len(cases)):
        try:
            case = cases.case_at(position, np.random.default_rng(args.seed + position))
        except RejectedCase as exc:
            skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
            continue
        labelled, _, _ = collect_case(
            case,
            guide,
            menus=args.menus,
            candidate_pool=args.candidate_pool,
            labels_per_menu=args.labels_per_menu,
            lp_limit=args.lp_trials,
            geometry_seconds=args.geometry_seconds,
            per_call_seconds=args.per_lp_seconds,
            seed=args.seed + position,
        )
        for row in labelled:
            rows.append(row)
            menus.add(row["menu_id"])
        print(
            json.dumps(
                {
                    "group": case.group,
                    "blocks": case.blocks,
                    "labels": len(labelled),
                    "menus": len({row["menu_id"] for row in labelled}),
                }
            ),
            flush=True,
        )
    if len(menus) < 2:
        raise RuntimeError("fewer than two labelled menus")
    with (output / "labels.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    summary = dict(
        config=config,
        elapsed_seconds=time.perf_counter() - started,
        skipped=skipped,
        labels=len(rows),
        menus=len(menus),
        lp_calls=sum(row["lp_calls"] for row in rows),
        labels_sha256=sha256(output / "labels.jsonl"),
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
