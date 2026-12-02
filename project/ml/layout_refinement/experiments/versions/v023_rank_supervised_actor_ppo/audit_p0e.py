"""P0E: raw, old Actor, rank-supervised Actor, and PPO-finetuned Actor."""

import argparse
from pathlib import Path
import json
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import (
    Policy as V2Policy,
)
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
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.audit_p0d import (
    aggregate,
    run_v2,
    run_v3,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
)
from project.scripts.experiment_store import sha256


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-checkpoint", type=Path, required=True)
    parser.add_argument("--supervised-checkpoint", type=Path, required=True)
    parser.add_argument("--finetuned-checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--fast-scores", type=int, default=256)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--geometry-seconds", type=float, default=60.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261127, 20261128, 20261129])
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    output.mkdir(parents=True)
    old_policy = V2Policy.load(args.old_checkpoint)
    supervised_policy = Policy.load(args.supervised_checkpoint)
    finetuned_policy = Policy.load(args.finetuned_checkpoint)
    for policy in (old_policy, supervised_policy, finetuned_policy):
        if policy.metadata.get("groupflow_used") is not False:
            raise ValueError("P0E requires reference-only checkpoints")
    reference_model = load_reference_model(args.reference_model)
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    config = dict(
        phase="P0E",
        checkpoint_sha256={
            "old": sha256(args.old_checkpoint),
            "supervised": sha256(args.supervised_checkpoint),
            "finetuned": sha256(args.finetuned_checkpoint),
        },
        reference_model_sha256=sha256(args.reference_model),
        data_source=cases.source,
        groupflow_used=False,
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    )
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    started = time.perf_counter()
    rows, skipped = [], {}
    for search_seed in args.seeds:
        for position in range(len(cases)):
            try:
                case = cases.case_at(position, np.random.default_rng(args.seed + position))
            except RejectedCase as exc:
                skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
                continue
            proposal_seed = int(search_seed) + int(case.blocks) * 1009
            raw = run_v2(case, old_policy, reference_model, args, use_policy=False, proposal_seed=proposal_seed)
            old = run_v2(case, old_policy, reference_model, args, use_policy=True, proposal_seed=proposal_seed)
            supervised = run_v3(case, supervised_policy, reference_model, args, proposal_seed)
            finetuned = run_v3(case, finetuned_policy, reference_model, args, proposal_seed)
            row = dict(
                group=case.group,
                blocks=case.blocks,
                seed=search_seed,
                initial=raw["initial"],
                raw=raw["selected"],
                old_actor=old["selected"],
                supervised_actor=supervised["selected"],
                finetuned_actor=finetuned["selected"],
                graph_changed={
                    "old_actor": raw["graph"]["cache_sha256"] != old["graph"]["cache_sha256"],
                    "supervised_actor": raw["graph"]["cache_sha256"] != supervised["graph"]["cache_sha256"],
                    "finetuned_actor": raw["graph"]["cache_sha256"] != finetuned["graph"]["cache_sha256"],
                },
                supervised_vs_finetuned_graph=(
                    supervised["graph"]["cache_sha256"] != finetuned["graph"]["cache_sha256"]
                ),
                new_lp_calls={
                    "raw": 28,
                    "old_actor": 28,
                    "supervised_actor": 28,
                    "finetuned_actor": 28,
                },
                graph={
                    "raw": raw["graph"],
                    "old_actor": old["graph"],
                    "supervised_actor": supervised["graph"],
                    "finetuned_actor": finetuned["graph"],
                },
            )
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no P0E rows completed")
    methods = ("raw", "old_actor", "supervised_actor", "finetuned_actor")
    summary = dict(
        config=config,
        pairs=len(rows),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(rows, methods),
        graph_changed={
            key: sum(row["graph_changed"][key] for row in rows)
            for key in ("old_actor", "supervised_actor", "finetuned_actor")
        },
        supervised_vs_finetuned_graph_changed=sum(row["supervised_vs_finetuned_graph"] for row in rows),
        supervised_vs_finetuned_cost_changed=sum(
            abs(row["supervised_actor"] - row["finetuned_actor"]) > 1e-9 for row in rows
        ),
        rows=rows,
    )
    (output / "p0e.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"aggregate": summary["aggregate"], "elapsed_seconds": summary["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
