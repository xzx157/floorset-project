"""Compare frozen rollout Q with v055 Q and the matched raw frontier."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import torch

from project.scripts.experiment_store import save_json, sha256
from ..v020_reference_graph_ppo.runtime import load_reference_model
from ..v055_topology_a_q.audit import compare, summarize
from ..v055_topology_a_q.cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, SCALES, LegalizedCases
from ..v055_topology_a_q.policy import DispatchPolicy
from ..v055_topology_a_q.search import SearchBudget
from .policy import RolloutPolicy


BASELINE = (Path(__file__).parent.parent / "v055_topology_a_q/checkpoints"
            / "topology_a_supported_20261126")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026112617)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if (args.per_scale < 1 or len(set(args.scales)) != len(args.scales)
            or output.exists() or not output.is_relative_to(PROJECT)):
        parser.error("use unique scales, positive sample counts and a new project output")

    torch.set_num_threads(2)
    cases = LegalizedCases(args.data, "validation", args.scales, args.per_scale, args.seed)
    paths = {"old_q": args.baseline / "q.npz", "new_q": args.models / "q.npz"}
    budget = SearchBudget()
    reference_hash = sha256(args.reference)
    hashes = {name: sha256(path) for name, path in paths.items()}
    for name, path in paths.items():
        record = json.loads(path.with_name("summary.json").read_text(encoding="utf-8"))
        if record["q_sha256"] != hashes[name] or record["reference_sha256"] != reference_hash:
            raise ValueError(f"{name} checkpoint or proxy differs from its training record")
        if record["budget"] != asdict(budget):
            raise ValueError(f"{name} was trained with a different search budget")
        for key in ("initial", "manifest_sha256", "split_audit_sha256",
                    "stage_one_checkpoint_sha256", "legalizer_entry_sha256"):
            if record["source"][key] != cases.source[key]:
                raise ValueError(f"{name} training and validation {key} differ")

    learned = RolloutPolicy.load(paths["new_q"])
    policies = {"old_q": DispatchPolicy.load(paths["old_q"]), "new_q": learned}
    if learned.margin != 0.:
        policies["ungated_q"] = replace(learned, margin=0.)
    rows = compare(cases, load_reference_model(args.reference), policies, budget, args.seed)
    summary = summarize(rows)
    report = {
        "cases": len(rows), "source": cases.source, "budget": asdict(budget),
        "scales": args.scales, "per_scale": args.per_scale, "seed": args.seed,
        "initialization_seconds": cases.initialization_seconds,
        "checkpoint_sha256": dict(reference=reference_hash, **hashes),
        "margin": learned.margin, "summary": summary, "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps(summary), flush=True)
    return 0 if all(row["feasible"] == len(rows) for row in summary.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
