"""Compare learned and heuristic controllers on the untouched internal split."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from project.scripts.experiment_store import save_json, sha256

from ..v003_topology_ppo.ecbl import Incompatible
from ..v003_topology_ppo.search import SearchConfig
from ..v006_annealed_sizing.sizing import AnnealingConfig
from ..v012_budgeted_guided.search import GuidedSearchBudget
from ..v013_calibrated_quality.search import GuidedSearchConfig, GuidedTopologyRefiner
from ..v020_reference_graph_ppo.runtime import (
    load_reference_model, load_reference_policy, official_metrics, score_total,
)
from ..v043_action_attention_refinement.policy import ActionAttentionPolicy
from ..v043_action_attention_refinement.search import GARLConfig
from ..v044_finalist_selector.selector import FinalistSelector
from ..v047_rl_proposal_ga.search import RLProposalGARefiner
from .cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, SCALES, InternalCases
from .moves import warmup
from .policy import OperatorPolicy
from .search import OPERATORS, OperatorConfig, OperatorRefiner


VERSIONS = Path(__file__).resolve().parent.parent
PROPOSAL_POLICY = VERSIONS / "v043_action_attention_refinement/checkpoints/action_attention_policy_v3_20261125.pt"
PROPOSAL_SELECTOR = VERSIONS / "v044_finalist_selector/checkpoints/finalist_selector_v7_20261125.pt"
METHODS = ("cycle", "adaptive", "myopic", "q", "stock_raw", "proposal_ga")
RELABELED = ("myopic_official", "q_official")


def summarize(rows, names):
    summary = {}
    for name in names:
        scores = [row[name] for row in rows]
        comparisons = {}
        for control in names:
            if control == name:
                continue
            delta = np.array([row[name]["value"] - row[control]["value"] for row in rows])
            comparisons[control] = [int((delta < -1e-8).sum()), int((abs(delta) <= 1e-8).sum()),
                                    int((delta > 1e-8).sum())]
        summary[name] = dict(
            weighted_cost=score_total(
                [dict(blocks=row["blocks"], value=row[name]["value"]) for row in rows], "value"),
            mean_cost=float(np.mean([score["value"] for score in scores])),
            feasible=sum(score["feasible"] for score in scores),
            mean_solve_seconds=float(np.mean([score["solve_seconds"] for score in scores])),
            mean_search_seconds=float(np.mean([score["search_seconds"] for score in scores])),
            mean_lp=float(np.mean([score["lp_calls"] for score in scores])),
            mean_candidates=float(np.mean([score["candidates"] for score in scores])),
            mean_scored=float(np.mean([score["scored"] for score in scores])),
            mean_operator_calls=float(np.mean([score.get("steps", 0) for score in scores])),
            operator_calls={action: sum(score.get("operator_calls", {}).get(action, 0)
                                        for score in scores) for action in OPERATORS},
            win_tie_loss=comparisons,
        )
    return summary


def record(case, layout, search_seconds, lp_calls=0, candidates=0, scored=0, **details):
    metrics = official_metrics(case, layout)
    return dict(value=float(metrics.cost), feasible=bool(metrics.is_feasible),
                solve_seconds=case.initial_seconds + search_seconds,
                search_seconds=search_seconds, lp_calls=lp_calls, candidates=candidates,
                scored=scored, official=asdict(metrics), **details)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--official-checkpoint-dir", type=Path)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026112502)
    parser.add_argument("--methods", nargs="+", choices=METHODS + RELABELED, default=METHODS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.per_scale < 1:
        parser.error("positive per-scale count required")
    if set(args.methods).intersection(RELABELED) and args.official_checkpoint_dir is None:
        parser.error("relabelled methods require --official-checkpoint-dir")
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    output.mkdir(parents=True)
    torch.set_num_threads(2)

    init_start = time.perf_counter()
    warmup()
    reference = load_reference_model(args.reference_model)
    config = OperatorConfig()
    direct, legacy, hashes = {}, {}, dict(reference=sha256(args.reference_model))
    for name in args.methods:
        if name in ("q", "myopic") + RELABELED:
            directory = args.official_checkpoint_dir if name in RELABELED else args.checkpoint_dir
            path = directory / ("model.pt" if name.startswith("q") else "myopic.pt")
            direct[name] = OperatorRefiner(reference, OperatorPolicy.load(path))
            hashes[name] = sha256(path)
        elif name in ("cycle", "adaptive"):
            direct[name] = OperatorRefiner(reference)
    annealing = AnnealingConfig(proposals=32, lp_trials=4)
    if "stock_raw" in args.methods:
        policy, hashes["stock_parent"] = load_reference_policy()
        legacy["stock_raw"] = GuidedTopologyRefiner(
            policy, reference, None,
            GuidedSearchConfig(use_policy=False, use_prediction=False, finalists=6, search_fraction=.90),
            annealing=annealing,
        )
    if "proposal_ga" in args.methods:
        hashes |= {"proposal_policy": sha256(PROPOSAL_POLICY), "proposal_selector": sha256(PROPOSAL_SELECTOR)}
        legacy["proposal_ga"] = RLProposalGARefiner(
            ActionAttentionPolicy.load(PROPOSAL_POLICY), reference,
            GARLConfig(population_size=16, elite_count=4, generations=8,
                       max_raw_evaluations=128, seed_fast_scores=64, candidate_pool=12,
                       rl_population=False, finalists=6),
            selector=FinalistSelector.load(PROPOSAL_SELECTOR), selector_pool=12,
            proposal_probability=.6, proposal_candidate_pool=4, proposal_improvement_only=True,
            use_rl=False, geometry_config=SearchConfig(), annealing=annealing, rng_seed=args.seed,
        )
    initialization_seconds = time.perf_counter() - init_start

    cases = InternalCases(args.data, "validation", args.scales, args.per_scale, args.seed)
    rows = []
    names = ("groupflow", *args.methods)
    for count, case in enumerate(cases):
        search_seed = args.seed + count
        row = dict(group=case.group, blocks=case.blocks)
        row["groupflow"] = record(case, case.initial.layout, 0.)
        for name in args.methods:
            started = time.perf_counter()
            if name in direct:
                result = direct[name].refine(case.problem, case.initial, config, seed=search_seed,
                                             control=name if name in ("adaptive", "cycle") else None)
                elapsed = time.perf_counter() - started
                diag = result.diagnostics.copy()
                diag.pop("seconds")
                row[name] = record(case, result.layout, elapsed,
                                   candidates=diag.pop("trials"), **diag)
            else:
                budget = GuidedSearchBudget(
                    max_topology_trials=16384 if name == "stock_raw" else 128,
                    max_fast_scores=256 if name == "stock_raw" else 128,
                    max_expansions=256 if name == "stock_raw" else 8,
                    max_sizing_evaluations=7, max_geometry_calls=28,
                    max_seconds=10., geometry_max_seconds=.5, seed=search_seed,
                )
                try:
                    result = legacy[name].refine(case.problem, case.initial, budget)
                except Incompatible as error:
                    row[name] = record(case, case.initial.layout, time.perf_counter() - started,
                                       stop="incompatible_initial_topology", error=str(error))
                else:
                    elapsed = time.perf_counter() - started
                    row[name] = record(case, result.layout, elapsed, lp_calls=result.lp_calls,
                                       candidates=result.topology_trials, scored=result.fast_scores,
                                       stop=result.stop_reason)
        rows.append(row)
        print(json.dumps(dict(group=case.group, blocks=case.blocks,
                              costs={name: row[name]["value"] for name in names})), flush=True)
    aggregate = summarize(rows, names)
    save_json(output / "summary.json", dict(
        source=cases.source, scales=args.scales, per_scale=args.per_scale, seed=args.seed,
        operator_config=asdict(config), checkpoint_sha256=hashes,
        initialization_seconds=initialization_seconds, cases=len(rows), aggregate=aggregate,
    ))
    save_json(output / "diagnostics.json", rows)
    print(json.dumps(aggregate), flush=True)


if __name__ == "__main__":
    main()
