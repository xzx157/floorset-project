"""Audit contact repair and its contribution after the existing refiner."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from project.ml.layout_refinement.search import InitialPlacement
from project.scripts.experiment_store import checkpoint_paths, save_json, sha256

from ..v020_reference_graph_ppo.runtime import load_reference_model
from ..v048_operator_q.moves import warmup
from ..v048_operator_q.policy import OperatorPolicy
from ..v048_operator_q.search import OperatorRefiner
from ..v049_axis_slack_q.audit import aggregate, compare
from ..v049_axis_slack_q.cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, SCALES, V020Cases
from .search import ContactConfig, ContactRefiner


class Followup:
    def __init__(self, first, contacts):
        self.first, self.contacts = first, contacts

    def refine(self, problem, initial):
        first = self.first.refine(problem, initial)
        result = self.contacts.refine(problem, InitialPlacement(first.layout, initial.producer))
        result.diagnostics["lp_calls"] += first.diagnostics["lp_calls"]
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026112506)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if args.per_scale < 1 or output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a positive sample count and a new output inside project/")

    torch.set_num_threads(2)
    warmup()
    cases = V020Cases(args.data, "validation", args.scales, args.per_scale, args.seed)
    old_path = checkpoint_paths(
        PROJECT / "ml/initial_placement/experiments/versions/v039_v020_operator_q")["operator_q"]
    reference = load_reference_model()
    old = OperatorRefiner(reference, OperatorPolicy.load(old_path))
    contacts = ContactRefiner(reference)
    methods = {
        "v039": (old, ()), "contacts": (contacts, ()),
        "v039_contacts": (Followup(old, contacts), ()),
    }
    rows = compare(cases, methods)
    summary = aggregate(rows, methods)
    result = {
        "cases": len(rows), "source": cases.source, "scales": args.scales, "seed": args.seed,
        "per_scale": args.per_scale, "initialization_seconds": cases.initialization_seconds,
        "initial_seconds": sum(row["initial_seconds"] for row in rows),
        "checkpoint_sha256": {"operator_q": sha256(old_path), "reference": sha256(REFERENCE_MODEL)},
        "contact_config": asdict(ContactConfig()), "summary": summary, "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, result)
    print(json.dumps(summary), flush=True)
    return 0 if all(item["feasible"] == len(rows) for item in summary.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
