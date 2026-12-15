"""Compare equal-budget rule and learned ECBL search on frozen validation starts."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from project.scripts.experiment_store import sha256
from ..v020_reference_graph_ppo.runtime import official_metrics
from iccad2026_evaluate import compute_cost, compute_total_score
from .data import iter_starts
from .policy import Policy
from .search import refine


PROJECT = Path(__file__).resolve().parents[5]
PRIMARY_SCALE = 25.17 / 96.4282608
TOLERANCE = 1e-6
METHODS = ("v159", "rule", "policy")


def primary_medians():
    path = PROJECT / "docs/official/alpha_median_runtimes.csv"
    with path.open(encoding="utf-8-sig", newline="") as source:
        return {int(r["test_id"]) + 21: float(r["median_runtime_s"]) * PRIMARY_SCALE
                for r in csv.DictReader(source)}


def measure(case, layout, policy, budget):
    # Isolate each run from any in-place search updates. Time only the entire refine call.
    initial = layout.copy()
    started = time.perf_counter()
    output, stats = refine(case.problem, initial, policy=policy, budget=budget)
    elapsed = time.perf_counter() - started
    return output, dict(extra_seconds=elapsed, reported_seconds=float(stats["seconds"]),
                        actions=int(stats["actions"]), trials=int(stats["trials"]),
                        accepted=bool(stats["accepted"]), bound=float(stats["bound"]))


def score(case, layout, seconds, median, stats):
    metrics = official_metrics(case, layout)
    total = seconds + stats["extra_seconds"]
    proxy = compute_cost(metrics.hpwl_gap, metrics.area_gap, metrics.violations_relative,
                         total / median, metrics.is_feasible)
    return dict(stats, seconds=total, local=float(metrics.cost), timed_proxy=float(proxy),
                hard_legal=bool(metrics.is_feasible), nonnegative=bool((layout[:, :2] >= 0).all()),
                boundary=int(metrics.boundary_violations), grouping=int(metrics.grouping_violations),
                mib=int(metrics.mib_violations), hpwl_gap=float(metrics.hpwl_gap),
                area_gap=float(metrics.area_gap))


def paired_rows(starts, policy):
    medians = primary_medians()
    policies = {"rule": None, "policy": policy}
    idle = dict(extra_seconds=0., reported_seconds=0., actions=0, trials=0, accepted=False, bound=1.)
    active = 0
    for case, layout, row in iter_starts(starts, "validation"):
        median = medians[case.blocks]
        order = []
        runs = {}
        if row["boundary"] or row["grouping"]:
            if active == 0:
                # Discard the first eligible pair, then re-run it from the same start.
                for model in policies.values():
                    measure(case, layout, model, policy.budget)
            order = list(policies) if active % 2 == 0 else list(reversed(policies))
            for name in order:
                runs[name] = measure(case, layout, policies[name], policy.budget)
            active += 1

        # Keep all reference metrics outside both timed calls.
        base = score(case, layout, row["seconds"], median, idle)
        results = {"v159": base}
        for name in policies:
            if name in runs:
                output, stats = runs[name]
                results[name] = score(case, output, row["seconds"], median, stats)
            else:
                results[name] = base.copy()
        same = not runs or np.array_equal(runs["rule"][0], runs["policy"][0])
        yield dict(group=case.group, blocks=case.blocks, estimated_median_seconds=median,
                   order=order, identical_rule_policy_layout=same, results=results)


def compare(rows, candidate, reference):
    counts = {}
    for field in ("local", "timed_proxy"):
        delta = [r["results"][candidate][field] - r["results"][reference][field] for r in rows]
        wins = sum(d < -TOLERANCE for d in delta)
        losses = sum(d > TOLERANCE for d in delta)
        counts[field] = dict(improved=wins, tied=len(rows) - wins - losses, regressed=losses)
    return counts


def summarize(rows):
    blocks = [row["blocks"] for row in rows]
    summary = dict(cases=len(rows), searched=sum(bool(r["order"]) for r in rows),
                   identical_rule_policy_layouts=sum(r["identical_rule_policy_layout"] for r in rows))
    for name in METHODS:
        results = [row["results"][name] for row in rows]
        totals = {key: sum(r[key] for r in results) for key in (
            "seconds", "extra_seconds", "hard_legal", "nonnegative", "boundary", "grouping",
            "mib", "actions", "trials", "accepted")}
        for field in ("local", "timed_proxy"):
            totals[field] = compute_total_score([r[field] for r in results], blocks)
        summary[name] = totals
    for name, other in (("rule", "policy"), ("policy", "rule")):
        summary[name]["exclusive_hits"] = sum(
            r["results"][name]["accepted"] and not r["results"][other]["accepted"] for r in rows)
        summary[f"{name}_vs_v159"] = compare(rows, name, "v159")
    summary["policy_vs_rule"] = compare(rows, "policy", "rule")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(PROJECT):
        parser.error("Choose a new output file under project/.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    policy = Policy.load(args.policy)
    rows = list(paired_rows(args.starts, policy))
    if not rows:
        parser.error("No internal validation starts found.")
    summary = summarize(rows)
    report = dict(
        split="internal_validation", starts_sha256=sha256(args.starts / "starts.json"),
        policy_sha256=sha256(args.policy), budget=policy.budget, tolerance=TOLERANCE,
        primary_scale=PRIMARY_SCALE,
        timing="Estimated primary scenario using block-matched Alpha medians. Recorded v159 solve "
               "seconds plus one warmed refine call per active case. Timing can fluctuate between "
               "runs. Model loading and scoring are excluded.",
        exclusive_hits="Cases with an accepted action from only this strategy.",
        summary=summary, rows=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
