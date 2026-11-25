"""Replay final selection on frozen historical layouts without rerunning search."""

import argparse
import json
from pathlib import Path
import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import REFERENCE_FEATURES
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.models import Regressor
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import CalibratedObjective
from project.scripts.experiment_store import sha256

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "project/ml/layout_refinement/experiments"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=BASE / "benchmarks/guided-topology-validation-20261123")
    parser.add_argument("--data", type=Path, default=ROOT / "project/ml/initial_placement/data/transformer")
    parser.add_argument("--references", type=Path, default=BASE / "versions/v013_calibrated_quality/checkpoints/references_20261123.npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT / "project"):
        parser.error("use a new project output")
    summary = json.loads((args.benchmark / "summary.json").read_text(encoding="utf-8"))
    if summary["split"] != "validation":
        raise ValueError("this replay is an internal validation audit")
    layouts = {(r["case"], r["seed"]): r["layouts"] for r in
               (json.loads(s) for s in (args.benchmark / "layouts.jsonl").read_text(encoding="utf-8").splitlines())}
    model = Regressor.load(args.references, REFERENCE_FEATURES, "reference")
    cases = LazyGroupFlowCases(args.data, "validation")
    shards = {r["sha256"]: i for i, r in enumerate(cases.data.records)}
    rows = []
    for record in summary["records"]:
        inputs, _ = cases.solve_inputs(shards[record["shard_sha256"]], record["layout_index"])
        problem = ProblemInput.from_solve(*inputs)
        objective = CalibratedObjective(problem, model)
        pool = {name: np.array(layouts[record["case"], record["seed"]][name]) for name in ("periodic8", "guided64")}
        for layout in pool.values():
            if not check_layout(problem, layout).is_feasible:
                raise ValueError("historical hard constraint mismatch")
        official = {name: record["results"][name]["cost"] for name in pool}
        old_scores = {name: record["results"][name]["proxy"] for name in pool}
        new_scores = {name: objective.measure(layout)[0] for name, layout in pool.items()}
        old, new = min(pool, key=old_scores.get), min(pool, key=new_scores.get)
        oracle = min(official.values())
        rows.append(dict(blocks=record["blocks"], layout_index=record["layout_index"], seed=record["seed"],
                         official=official, old_scores=old_scores, calibrated_scores=new_scores,
                         old_choice=old, calibrated_choice=new, old_cost=official[old], calibrated_cost=official[new],
                         oracle_cost=oracle, old_regret=official[old] - oracle, calibrated_regret=official[new] - oracle))
    weights = np.exp((np.array([r["blocks"] for r in rows]) - 120) / 12)
    aggregate = dict(paired_pools=len(rows), candidates_per_pool=2,
                     old_misselections=sum(r["old_regret"] > 1e-7 for r in rows),
                     calibrated_misselections=sum(r["calibrated_regret"] > 1e-7 for r in rows),
                     **{key: float(np.average([r[key] for r in rows], weights=weights)) for key in
                        ("old_cost", "calibrated_cost", "oracle_cost", "old_regret", "calibrated_regret")})
    result = dict(aggregate=aggregate, rows=rows, reference_sha256=sha256(args.references),
                  historical_summary_sha256=sha256(args.benchmark / "summary.json"),
                  historical_layouts_sha256=sha256(args.benchmark / "layouts.jsonl"),
                  source_sha256=sha256(Path(__file__)), limitation="Only two historically returned candidates per problem; not an end-to-end search result.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(aggregate), flush=True)


if __name__ == "__main__":
    main()
