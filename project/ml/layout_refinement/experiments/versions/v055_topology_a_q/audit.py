"""Compare four expansion controls on paired post-legalization inputs."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from project.scripts.experiment_store import save_json, sha256
from ..v013_calibrated_quality.objective import CalibratedObjective
from ..v020_reference_graph_ppo.runtime import load_reference_model, official_metrics, score_total
from .cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, SCALES, LegalizedCases
from .policy import DispatchPolicy
from .search import GeometrySelection, SearchBudget, TopologySearch, search_diagnostics


def compare(cases, reference, policies, budget, seed):
    methods = {"direct": None, "raw": None, "adaptive": None, **policies}
    rows = []
    for index, item in enumerate(cases):
        started = time.perf_counter()
        case = item.case
        objective = CalibratedObjective(case.problem, reference)
        search = TopologySearch(case.problem, item.layout, objective, budget, seed + index)
        setup = time.perf_counter() - started
        geometry = GeometrySelection(case.problem, item.layout, item.neural, objective, budget)
        outcomes = {}
        row = {"group": case.group, "blocks": case.blocks, "legalizer_sha256": item.layout_sha256,
               "legalize_seconds": item.seconds, "methods": {}}
        for control, policy in methods.items():
            started = time.perf_counter()
            state = None if control == "direct" else search.rollout(control, policy)
            finalists = search.finalists(state)
            search_seconds = (time.perf_counter() - started + setup) if control != "direct" else 0.
            selected = geometry.choose(finalists)
            if id(selected.winner) not in outcomes:
                outcomes[id(selected.winner)] = official_metrics(case, selected.winner.layout)
            score = outcomes[id(selected.winner)]
            row[control] = float(score.cost)
            diag = selected.diagnostics()
            row["methods"][control] = {
                **search_diagnostics(search, state), **diag,
                "feasible": bool(score.is_feasible),
                "charged_solve_seconds": item.seconds + search_seconds + diag["a_seconds"],
                "topology_seconds": search_seconds,
                "shortlist": [hashlib.sha256(layout.tobytes()).hexdigest() for layout in finalists],
            }
        row["unique_a_calls"] = len(geometry.cache) + 1
        rows.append(row)
        print(f"{case.blocks:3d} blocks  " + "  ".join(f"{k}={row[k]:.7f}" for k in methods), flush=True)
    return rows


def summarize(rows):
    summary = {}
    for name in rows[0]["methods"]:
        costs = np.array([row[name] for row in rows])
        work = [row["methods"][name] for row in rows]
        vs_direct = costs - np.array([row["direct"] for row in rows])
        vs_raw = costs - np.array([row["raw"] for row in rows])
        summary[name] = {
            "weighted": score_total(rows, name), "mean": float(costs.mean()),
            "feasible": sum(item["feasible"] for item in work),
            "wins_ties_losses_vs_direct": outcomes(vs_direct),
            "wins_ties_losses_vs_raw": outcomes(vs_raw),
            "shortlist_changes_vs_raw": sum(row["methods"][name]["shortlist"] != row["methods"]["raw"]["shortlist"]
                                            for row in rows),
            "root_replacements": sum(item["replaced_root"] for item in work),
            "encoding_errors": sum(item["encoding_error"] is not None for item in work) if name != "direct" else 0,
            **{key: sum(item[key] for item in work)
               for key in ("fast_scores", "topology_trials", "a_calls", "a_seconds",
                           "topology_seconds", "charged_solve_seconds")},
        }
    return summary


def outcomes(delta):
    return [int((delta < -1e-8).sum()), int((abs(delta) <= 1e-8).sum()), int((delta > 1e-8).sum())]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026112602)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if args.per_scale < 1 or output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose positive sample counts and a new project output")
    torch.set_num_threads(2)
    train = json.loads((args.models / "summary.json").read_text(encoding="utf-8"))
    paths = {name: args.models / f"{name}.npz" for name in ("myopic", "q")}
    policies = {name: DispatchPolicy.load(path) for name, path in paths.items()}
    hashes = {name: sha256(path) for name, path in paths.items()}
    reference_hash = sha256(args.reference)
    if any(hash_value != train[f"{name}_sha256"] for name, hash_value in hashes.items()):
        raise ValueError("policy files differ from the recorded training output")
    if reference_hash != train["reference_sha256"]:
        raise ValueError("validation must use the training reference proxy")
    cases = LegalizedCases(args.data, "validation", args.scales, args.per_scale, args.seed)
    for key in ("initial", "manifest_sha256", "split_audit_sha256",
                "stage_one_checkpoint_sha256", "legalizer_entry_sha256"):
        if train["source"][key] != cases.source[key]:
            raise ValueError(f"training and validation {key} differ")

    budget = SearchBudget(**train["budget"])
    rows = compare(cases, load_reference_model(args.reference), policies, budget, args.seed)
    summary = summarize(rows)
    report = {
        "cases": len(rows), "source": cases.source, "budget": asdict(budget),
        "scales": args.scales, "per_scale": args.per_scale, "seed": args.seed,
        "initialization_seconds": cases.initialization_seconds,
        "time_accounting": "shared exact legalizer and A results; calls and measured A time charged to each user",
        "checkpoint_sha256": dict(reference=reference_hash, **hashes),
        "summary": summary, "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps(summary), flush=True)
    return 0 if all(item["feasible"] == len(rows) for item in summary.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
