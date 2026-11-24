"""P0R: measure raw beam quality as a function of fast-score budget."""

import argparse
from dataclasses import replace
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
    REFERENCE_ACTOR,
    REFERENCE_MODEL,
    ReferenceGraphCases,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    load_reference_model,
    load_reference_policy,
    score_total,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy as StructuralPolicy,
)
from project.ml.layout_refinement.experiments.versions.v030_control_baselines.audit_p0k import (
    priority_search,
)
from project.scripts.experiment_store import sha256


def _method(budget):
    return f"beam_{int(budget)}"


def aggregate(rows, budgets):
    budgets = tuple(sorted({int(value) for value in budgets}))
    baseline = _method(budgets[0])
    result = {
        _method(budget): dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[_method(budget)]) for row in rows],
                "value",
            ),
            mean=float(np.mean([row[_method(budget)] for row in rows])),
            wins_vs_baseline=int(sum(
                row[_method(budget)] < row[baseline] - 1e-9 for row in rows
            )),
            ties_vs_baseline=int(sum(
                abs(row[_method(budget)] - row[baseline]) <= 1e-9 for row in rows
            )),
            losses_vs_baseline=int(sum(
                row[_method(budget)] > row[baseline] + 1e-9 for row in rows
            )),
            finite_costs=int(sum(
                np.isfinite(row[_method(budget)]) for row in rows
            )),
            observed_fast_scores=sorted(
                {int(row["graph"][_method(budget)]["fast_scores"]) for row in rows}
            ),
            observed_lp=sorted(
                {int(row["lp_calls"][_method(budget)]) for row in rows}
            ),
        )
        for budget in budgets
    }
    result["baseline"] = baseline
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--perturb-steps", type=int, nargs="+", default=DEFAULT_PERTURB_STEPS)
    parser.add_argument("--fast-budgets", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--target-lp", type=int, default=28)
    parser.add_argument("--geometry-seconds", type=float, default=120.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=20261260)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    budgets = tuple(sorted({int(value) for value in args.fast_budgets}))
    if not budgets or budgets[0] < 1:
        parser.error("fast-score budgets must be positive")
    if args.per_scale < 1 or args.proposals < 1:
        parser.error("per-scale and proposals must be positive")
    if args.target_lp != 28:
        parser.error("P0R is defined at exactly 28 LP")
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    output.mkdir(parents=True)

    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=args.perturb_steps,
        sample_seed=args.seed,
    )
    reference_model = load_reference_model(args.reference_model)
    args._policy = StructuralPolicy.from_v2(load_reference_policy(REFERENCE_ACTOR)[0])
    config = dict(
        phase="P0R",
        groupflow_used=False,
        data_source=cases.source,
        reference_model_sha256=sha256(args.reference_model),
        reference_actor_sha256=sha256(REFERENCE_ACTOR),
        fast_budgets=list(budgets),
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key != "_policy"
        },
    )
    (output / "config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    rows, skipped = [], {}
    started = time.perf_counter()
    for position in range(len(cases)):
        try:
            case = cases.case_at(position, np.random.default_rng(args.seed + position))
        except RejectedCase as exc:
            skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
            continue
        proposal_seed = int(args.seed + 10000 + case.blocks * 1009)
        row = dict(
            group=case.group,
            blocks=int(case.blocks),
            perturb_steps=int(case.perturb_steps),
            initial=None,
            lp_calls={},
            graph={},
        )
        for budget in budgets:
            args.fast_scores = budget
            result = priority_search(
                replace(case, cache={}),
                reference_model,
                args,
                proposal_seed=proposal_seed,
                use_policy=False,
            )
            if row["initial"] is None:
                row["initial"] = result["initial"]
            elif abs(row["initial"] - result["initial"]) > 1e-9:
                raise RuntimeError(f"budget runs changed the initial cost for {case.group}")
            row[_method(budget)] = result["cost"]
            row["lp_calls"][_method(budget)] = result["lp_calls"]
            row["graph"][_method(budget)] = result["graph"]
        rows.append(row)
        print(
            json.dumps(
                {
                    key: value
                    for key, value in row.items()
                    if key != "graph"
                },
                allow_nan=False,
            ),
            flush=True,
        )
    if not rows:
        raise RuntimeError("no P0R rows completed")
    summary = dict(
        cases=len(rows),
        per_scale=args.per_scale,
        sample_seed=args.seed,
        skip_count=sum(skipped.values()),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(rows, budgets),
        rows=rows,
    )
    (output / "p0r.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "aggregate": summary["aggregate"],
                "skip_count": summary["skip_count"],
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
