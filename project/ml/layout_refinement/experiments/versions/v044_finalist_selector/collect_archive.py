"""Collect real sizing labels from the final GA/action-RL archive."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import (
    ECBL,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import (
    SearchConfig,
)
from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig,
)
from project.ml.layout_refinement.experiments.versions.v012_budgeted_guided.search import (
    GuidedSearchBudget,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import (
    CalibratedObjective,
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
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.environment import (
    RelationalEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.genome import (
    decode_raw,
)
from project.ml.layout_refinement.experiments.versions.v042_sizing_aware_accept_reject.search import (
    GARLConfig,
)
from project.ml.layout_refinement.experiments.versions.v043_action_attention_refinement.policy import (
    ActionAttentionPolicy,
)
from project.ml.layout_refinement.experiments.versions.v043_action_attention_refinement.search import (
    ActionAttentionGARefiner,
)
from project.scripts.experiment_store import sha256

from .collect import _row, _size_node


class _ArchiveRecorder(ActionAttentionGARefiner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.archive_items = []

    def _select_finalists(
        self,
        archive,
        initial,
        problem,
        sizes,
        reference_xy,
        objective,
    ):
        self.archive_items = list(archive.values())
        return super()._select_finalists(
            archive,
            initial,
            problem,
            sizes,
            reference_xy,
            objective,
        )


def _budget(args, seed):
    return GuidedSearchBudget(
        max_topology_trials=args.raw_evaluations,
        max_fast_scores=args.raw_evaluations,
        max_expansions=args.generations,
        max_sizing_evaluations=7,
        max_geometry_calls=28,
        max_seconds=args.search_seconds,
        geometry_max_seconds=args.per_lp_seconds,
        seed=seed,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--split", choices=("training", "validation"), default="training")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--raw-evaluations", type=int, default=128)
    parser.add_argument("--seed-fast-scores", type=int, default=64)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--rl-children", type=int, default=1)
    parser.add_argument("--rl-steps", type=int, default=3)
    parser.add_argument("--candidate-pool", type=int, default=12)
    parser.add_argument("--archive-labels", type=int, default=6)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--lp-trials", type=int, default=4)
    parser.add_argument("--per-lp-seconds", type=float, default=.5)
    parser.add_argument("--search-seconds", type=float, default=90.)
    parser.add_argument("--sample-seed", type=int, default=20261310)
    parser.add_argument("--seed", type=int, default=20261340)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(
        args.per_scale,
        args.raw_evaluations,
        args.seed_fast_scores,
        args.generations,
        args.population,
        args.candidate_pool,
        args.archive_labels,
        args.proposals,
        args.lp_trials,
    ) < 1:
        parser.error("collection counts must be positive")
    if args.search_seconds <= 0 or args.per_lp_seconds <= 0:
        parser.error("search time values must be positive")
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output inside project/")
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.sample_seed,
    )
    reference = load_reference_model(args.reference_model)
    policy = ActionAttentionPolicy.load(args.policy)
    geometry = SearchConfig()
    annealing = AnnealingConfig(
        proposals=args.proposals,
        lp_trials=args.lp_trials,
    )
    config = GARLConfig(
        population_size=args.population,
        elite_count=max(2, args.population // 4),
        generations=args.generations,
        max_raw_evaluations=args.raw_evaluations,
        seed_fast_scores=args.seed_fast_scores,
        candidate_pool=args.candidate_pool,
        rl_children=args.rl_children,
        rl_steps=args.rl_steps,
        rl_population=True,
        finalists=6,
    )
    rows, skipped = [], {}
    started = time.perf_counter()
    for case_index in range(len(cases)):
        try:
            case = cases.case_at(
                case_index,
                np.random.default_rng(args.sample_seed + case_index),
            )
        except RejectedCase as exc:
            skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
            continue
        objective = CalibratedObjective(case.problem, reference)
        root_topology = (
            case.initial.topology
            if case.initial.topology is not None
            else ECBL.from_layout(case.initial.layout, extend_factor=2.)
        )
        root_env = RelationalEnvironment(
            case.problem,
            case.initial.layout,
            2.,
            reference,
            None,
            root_topology,
            objective=objective,
            global_limit=12,
            global_every=3,
            random_global=4,
            feature_period=8,
        )
        root_size = _size_node(
            root_env,
            root_env.root,
            {},
            geometry=geometry,
            annealing=annealing,
            per_lp_seconds=args.per_lp_seconds,
            seed=args.seed + case_index * 1009,
        )
        if not root_size["valid"]:
            skipped["invalid_root_sizing"] = skipped.get("invalid_root_sizing", 0) + 1
            continue
        refiner = _ArchiveRecorder(
            policy,
            reference,
            config,
            geometry_config=geometry,
            annealing=annealing,
            use_rl=True,
            rng_seed=args.seed,
        )
        refiner.refine(
            case.problem,
            case.initial,
            _budget(
                args,
                args.seed + case_index * 1009,
            ),
        )
        items = sorted(
            (
                item for item in refiner.archive_items
                if item.topology != root_topology
            ),
            key=lambda item: item.raw_cost,
        )[: args.archive_labels]
        sizes = case.initial.layout[:, 2:]
        reference_xy = case.initial.layout[:, :2]
        cache = {}
        for item_index, item in enumerate(items):
            raw = decode_raw(case.problem, item.topology, sizes, reference_xy)
            if raw is None:
                continue
            env = RelationalEnvironment(
                case.problem,
                case.initial.layout,
                2.,
                reference,
                None,
                item.topology,
                objective=objective,
                global_limit=12,
                global_every=3,
                random_global=4,
                feature_period=8,
            )
            node = SimpleNamespace(
                topology=item.topology,
                raw=raw,
                raw_cost=float(item.raw_cost),
                depth=0,
            )
            result = _size_node(
                env,
                node,
                cache,
                geometry=geometry,
                annealing=annealing,
                per_lp_seconds=args.per_lp_seconds,
                seed=args.seed + case_index * 1009 + item_index * 101,
            )
            if result["valid"]:
                rows.append(
                    _row(
                        case,
                        item.topology,
                        item.raw_cost,
                        result["cost"],
                        root_size["cost"],
                        "archive",
                        item_index,
                    )
                )
        print(
            json.dumps(
                {
                    "group": case.group,
                    "blocks": case.blocks,
                    "labels": len(rows),
                }
            ),
            flush=True,
        )
    if not rows:
        raise RuntimeError("no archive sizing labels collected")
    output.write_text(
        "\n".join(json.dumps(row, allow_nan=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    report = dict(
        split=args.split,
        cases=len(cases),
        labels=len(rows),
        elapsed_seconds=time.perf_counter() - started,
        skipped=skipped,
        output=str(output),
        source=dict(
            policy_sha256=sha256(args.policy),
            reference_model_sha256=sha256(args.reference_model),
        ),
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    )
    report_path = output.with_suffix(".json")
    if report_path.exists():
        raise ValueError("refusing to overwrite archive collection report")
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
