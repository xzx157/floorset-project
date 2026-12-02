"""Entropy ablation on a rank-supervised Actor at fixed LP."""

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
    score_total,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.audit_p0d import (
    run_v2,
    run_v3,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
)
from project.ml.layout_refinement.experiments.versions.v023_rank_supervised_actor_ppo.ranking import (
    actor_scores,
    evaluate_rankings,
    load_menus,
)
from project.scripts.experiment_store import sha256


def parse_variants(values):
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"variant must be name=path: {value}")
        name, path = value.split("=", 1)
        if not name or name in result:
            raise ValueError("variant names must be unique and nonempty")
        result[name] = Path(path)
    return result


def policy_stats(policy, menus):
    rankings = evaluate_rankings(policy, menus)
    entropies, maxima = [], []
    for menu in menus:
        scores = actor_scores(policy, menu["features"])
        shifted = scores - scores.max()
        probability = np.exp(shifted)
        probability /= probability.sum()
        entropy = -float((probability * np.log(probability)).sum())
        entropies.append(entropy / np.log(len(probability)))
        maxima.append(float(probability.max()))
    rankings.update(
        normalized_entropy=float(np.mean(entropies)),
        mean_max_probability=float(np.mean(maxima)),
    )
    return rankings


def aggregate(rows, methods):
    return {
        method: dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[method]) for row in rows],
                "value",
            ),
            mean=float(np.mean([row[method] for row in rows])),
            wins_vs_initial=sum(row[method] < row["initial"] - 1e-9 for row in rows),
        )
        for method in methods
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-checkpoint", type=Path, required=True)
    parser.add_argument("--supervised-checkpoint", type=Path, required=True)
    parser.add_argument("--variant", action="append", required=True, help="name=checkpoint")
    parser.add_argument("--validation-labels", type=Path, required=True)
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
    variants = parse_variants(args.variant)
    old = V2Policy.load(args.old_checkpoint)
    supervised = Policy.load(args.supervised_checkpoint)
    loaded = {name: Policy.load(path) for name, path in variants.items()}
    menus = load_menus(args.validation_labels)
    ranking = dict(
        supervised=policy_stats(supervised, menus),
        **{name: policy_stats(policy, menus) for name, policy in loaded.items()},
    )
    reference_model = load_reference_model(args.reference_model)
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    methods = ("raw", "supervised", *variants)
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
            base = run_v3(case, supervised, reference_model, args, proposal_seed)
            values = {"raw": raw["selected"], "supervised": base["selected"]}
            graph = {"raw": raw["graph"], "supervised": base["graph"]}
            changed = {"supervised": raw["graph"]["cache_sha256"] != base["graph"]["cache_sha256"]}
            for name, policy in loaded.items():
                result = run_v3(case, policy, reference_model, args, proposal_seed)
                values[name] = result["selected"]
                graph[name] = result["graph"]
                changed[name] = base["graph"]["cache_sha256"] != result["graph"]["cache_sha256"]
            row = dict(
                group=case.group,
                blocks=case.blocks,
                seed=search_seed,
                initial=raw["initial"],
                **values,
                graph_changed=changed,
                new_lp_calls={method: 28 for method in methods},
                graph=graph,
            )
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no entropy-ablation rows completed")
    summary = dict(
        pairs=len(rows),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        ranking=ranking,
        aggregate=aggregate(rows, methods),
        graph_changed={
            name: sum(row["graph_changed"][name] for row in rows)
            for name in variants
        },
        rows=rows,
        hashes={
            "old": sha256(args.old_checkpoint),
            "supervised": sha256(args.supervised_checkpoint),
            **{name: sha256(path) for name, path in variants.items()},
        },
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"ranking": ranking, "aggregate": summary["aggregate"]}), flush=True)


if __name__ == "__main__":
    main()
