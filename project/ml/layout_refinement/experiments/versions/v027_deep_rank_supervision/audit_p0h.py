"""P0H: raw, local, shallow-cross, deep-cross, and deep-hybrid ranking."""

import argparse
from pathlib import Path
import json
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import (
    Policy as V2Policy,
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
from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.audit_p0f import (
    run_cross,
    run_hybrid,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-checkpoint", type=Path, required=True)
    parser.add_argument("--local-checkpoint", type=Path, required=True)
    parser.add_argument("--shallow-checkpoint", type=Path, required=True)
    parser.add_argument("--deep-checkpoint", type=Path, required=True)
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
    old = V2Policy.load(args.old_checkpoint)
    local = Policy.load(args.local_checkpoint)
    shallow = Policy.load(args.shallow_checkpoint)
    deep = Policy.load(args.deep_checkpoint)
    for policy in (local, shallow, deep):
        if policy.metadata.get("groupflow_used") is not False:
            raise ValueError("P0H requires reference-only checkpoints")
    reference_model = load_reference_model(args.reference_model)
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    rows, skipped = [], {}
    started = time.perf_counter()
    for search_seed in args.seeds:
        for position in range(len(cases)):
            try:
                case = cases.case_at(position, np.random.default_rng(args.seed + position))
            except RejectedCase as exc:
                skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
                continue
            proposal_seed = int(search_seed) + int(case.blocks) * 1009
            raw = run_v2(case, old, reference_model, args, use_policy=False, proposal_seed=proposal_seed)
            local_result = run_v3(case, local, reference_model, args, proposal_seed)
            shallow_result = run_cross(case, shallow, reference_model, args, actor_slots=1, proposal_seed=proposal_seed)
            deep_result = run_cross(case, deep, reference_model, args, actor_slots=1, proposal_seed=proposal_seed)
            hybrid = run_hybrid(case, local, deep, reference_model, args, proposal_seed)
            row = dict(
                group=case.group,
                blocks=case.blocks,
                seed=search_seed,
                initial=raw["initial"],
                raw=raw["selected"],
                local=local_result["selected"],
                shallow_cross=shallow_result["selected"],
                deep_cross=deep_result["selected"],
                deep_hybrid=hybrid["selected"],
                graph_changed={
                    "local": raw["graph"]["cache_sha256"] != local_result["graph"]["cache_sha256"],
                    "shallow_cross": raw["graph"]["cache_sha256"] != shallow_result["graph"]["cache_sha256"],
                    "deep_cross": raw["graph"]["cache_sha256"] != deep_result["graph"]["cache_sha256"],
                    "deep_hybrid": raw["graph"]["cache_sha256"] != hybrid["graph"]["cache_sha256"],
                },
                new_lp_calls={method: 28 for method in ("raw", "local", "shallow_cross", "deep_cross", "deep_hybrid")},
            )
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no P0H rows completed")
    methods = ("raw", "local", "shallow_cross", "deep_cross", "deep_hybrid")
    summary = dict(
        pairs=len(rows),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(rows, methods),
        graph_changed={name: sum(row["graph_changed"][name] for row in rows) for name in methods[1:]},
        rows=rows,
    )
    (output / "p0h.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"aggregate": summary["aggregate"], "elapsed_seconds": summary["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
