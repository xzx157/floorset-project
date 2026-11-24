"""P0P: compare GroupFlow and randomized legal starts under 28 LP."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.cases import (
    GroupFlowCases,
)
from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import (
    selected_cases,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    PROJECT,
    REFERENCE_MODEL,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    load_reference_model,
    official_metrics,
    score_total,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
)
from project.ml.layout_refinement.experiments.versions.v030_control_baselines.audit_p0k import (
    priority_search,
)
from project.ml.layout_refinement.experiments.versions.v034_groupflow_scale.audit_p0o import (
    GroupFlowGraphCase,
)
from project.scripts.experiment_store import sha256

from .random_start import random_legal_walk


def aggregate(rows):
    methods = ("groupflow", "reference_search", "random_initial", "random_search")
    result = {
        method: dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[method]) for row in rows],
                "value",
            ),
            mean=float(np.mean([row[method] for row in rows])),
            wins_vs_groupflow=sum(row[method] < row["groupflow"] - 1e-9 for row in rows),
            ties_vs_groupflow=sum(abs(row[method] - row["groupflow"]) <= 1e-9 for row in rows),
            losses_vs_groupflow=sum(row[method] > row["groupflow"] + 1e-9 for row in rows),
            wins_vs_reference_search=sum(
                row[method] < row["reference_search"] - 1e-9 for row in rows
            ),
            ties_vs_reference_search=sum(
                abs(row[method] - row["reference_search"]) <= 1e-9 for row in rows
            ),
            losses_vs_reference_search=sum(
                row[method] > row["reference_search"] + 1e-9 for row in rows
            ),
        )
        for method in methods
    }
    result["random_search_vs_random_initial"] = dict(
        wins=sum(row["random_search"] < row["random_initial"] - 1e-9 for row in rows),
        ties=sum(abs(row["random_search"] - row["random_initial"]) <= 1e-9 for row in rows),
        losses=sum(row["random_search"] > row["random_initial"] + 1e-9 for row in rows),
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--sample-seed", type=int, default=20261125)
    parser.add_argument("--random-steps", type=int, default=64)
    parser.add_argument("--fast-scores", type=int, default=256)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--geometry-seconds", type=float, default=120.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=20261250)
    parser.add_argument("--target-lp", type=int, default=28)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    if args.target_lp != 28 or args.random_steps < 1:
        parser.error("P0P requires 28 LP and positive random walks")
    output.mkdir(parents=True)
    baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))
    reference_rows = {row["group"]: row for row in baseline["rows"]}
    groups = GroupFlowCases(args.internal_data, "validation")
    policy = Policy.load(args.checkpoint)
    if policy.metadata.get("groupflow_used") is not False:
        raise ValueError("P0P Actor must record groupflow_used=false")
    reference_model = load_reference_model(args.reference_model)
    args._policy = policy
    rows = []
    started = time.perf_counter()
    for position, (shard_id, index) in enumerate(
        selected_cases(groups.data, args.per_scale, args.sample_seed)
    ):
        inputs, _ = groups.solve_inputs(shard_id, index)
        from project.ml.layout_refinement.geometry import ProblemInput

        problem = ProblemInput.from_solve(*inputs)
        initial = groups.initial(inputs)
        initial = replace(
            initial,
            layout=np.asarray(initial.layout, dtype=float),
        )
        metrics = groups.data.shards[shard_id][6][index].reshape(-1).numpy().copy()
        group = f"{groups.data.records[shard_id]['sha256'][:16]}:{index}"
        base_case = GroupFlowGraphCase(
            group=group,
            blocks=int(problem.block_count),
            problem=problem,
            initial=initial,
            target_metrics=metrics,
        )
        random_initial, accepted = random_legal_walk(
            problem,
            initial,
            steps=args.random_steps,
            extend_factor=2.,
            seed=args.seed + position * 101,
        )
        random_case = replace(base_case, initial=random_initial, cache={})
        random_score = official_metrics(
            random_case,
            np.asarray(random_initial.layout, dtype=float),
        )
        random_search = priority_search(
            replace(random_case, cache={}),
            reference_model,
            args,
            proposal_seed=args.seed + problem.block_count * 1009 + position,
            use_policy=False,
        )
        reference = reference_rows[group]
        row = dict(
            group=group,
            blocks=problem.block_count,
            random_seed=args.seed + position * 101,
            random_steps_accepted=int(accepted),
            groupflow=reference["groupflow"],
            reference_search=reference["topology_raw"],
            random_initial=float(random_score.cost),
            random_search=random_search["cost"],
            random_lp_calls=random_search["lp_calls"],
            feasible=bool(random_score.is_feasible),
        )
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no P0P rows completed")
    summary = dict(
        cases=len(rows),
        per_scale=args.per_scale,
        sample_seed=args.sample_seed,
        random_steps=args.random_steps,
        source=groups.source,
        checkpoint_sha256=sha256(args.checkpoint),
        baseline_report_sha256=sha256(args.baseline_report),
        reference_model_sha256=sha256(args.reference_model),
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(rows),
        rows=rows,
    )
    (output / "p0p.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "aggregate": summary["aggregate"],
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
