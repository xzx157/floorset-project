"""Compare stage-one and stage-two geometry after one shared topology screen."""

import argparse
from dataclasses import asdict
import json
import time
from pathlib import Path

import numpy as np
import torch

from project.ml.initial_placement.transformer_dataset import LayoutDataset
from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    DATA_ROOT,
    PROJECT,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    official_metrics,
    score_total,
)
from project.ml.layout_refinement.experiments.versions.v048_operator_q.cases import Case, solve_inputs
from project.scripts.experiment_store import save_json, sha256

from ..v049_axis_slack_q.cases import SCALES
from .pipeline import (
    OPERATOR_CHECKPOINT,
    REFERENCE_MODEL,
    STAGE_ONE_CHECKPOINT,
    TopologyConfig,
    TopologyScreen,
    TransformerLegalizer,
    geometry_a,
    geometry_b,
    load_stage_two,
)


def metrics(case, layout):
    result = official_metrics(case, layout)
    return {
        "cost": float(result.cost),
        "feasible": bool(result.is_feasible),
        "wire": float(result.hpwl_total),
        "area": float(result.bbox_area),
        "wire_gap": float(result.hpwl_gap),
        "area_gap": float(result.area_gap),
        "boundary": int(result.boundary_violations),
        "grouping": int(result.grouping_violations),
        "mib": int(result.mib_violations),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026112511)
    parser.add_argument("--topology-seconds", type=float, default=.5)
    parser.add_argument("--a-polish-factor", type=float, default=.0008)
    parser.add_argument("--a-shape-factor", type=float, default=.006)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if (args.per_scale < 1 or output.exists() or not output.is_relative_to(PROJECT)
            or args.topology_seconds < 0
            or args.a_polish_factor < 0
            or args.a_shape_factor < 0):
        parser.error("choose positive samples, nonnegative budgets, and a new output")

    torch.set_num_threads(2)
    data = LayoutDataset(args.data, "validation", preload=False)
    transformer = TransformerLegalizer()
    topology = TopologyScreen(TopologyConfig(
        max_seconds=args.topology_seconds,
        seed=args.seed,
    ))
    reference, policy = load_stage_two()
    pools = {blocks: [] for blocks in args.scales}
    for shard, index in data.indices:
        blocks = data.records[shard]["blocks"]
        if blocks in pools:
            pools[blocks].append((shard, index))
    rng = np.random.default_rng(args.seed)
    selected = []
    for blocks, pool in pools.items():
        if len(pool) < args.per_scale:
            raise ValueError(f"insufficient validation layouts for {blocks} blocks")
        selected.extend(pool[i] for i in rng.choice(len(pool), args.per_scale, replace=False))
    selected.sort()

    rows = []
    for shard_id, index in selected:
        record = data.records[shard_id]
        shard = data.shards[shard_id]
        inputs = solve_inputs(shard, index)
        case = Case(
            f"{record['sha256'][:16]}:{index}",
            int(inputs[0]),
            ProblemInput.from_solve(*inputs),
            None,
            0.,
            shard[6][index].numpy().copy(),
        )

        legalized = transformer.solve(*inputs)
        legal_metrics = metrics(case, legalized.layout)
        topology_result = topology.refine(case.problem, legalized.layout)
        topology_metrics = metrics(case, topology_result.layout)

        started = time.perf_counter()
        first_direct = geometry_a(
            case.problem,
            legalized.layout,
            np.asarray(legalized.diagnostics["neural_rectangles"]),
            seed=args.seed + index,
            polish_budget_factor=args.a_polish_factor,
            shape_budget_factor=args.a_shape_factor,
        )
        first_direct_metrics = metrics(case, first_direct.layout)
        first_direct_seconds = time.perf_counter() - started

        started = time.perf_counter()
        second_direct = geometry_b(
            case.problem,
            legalized.layout,
            reference=reference,
            operator_policy=policy,
            seed=args.seed + index,
        )
        second_direct_metrics = metrics(case, second_direct.layout)
        second_direct_seconds = time.perf_counter() - started

        started = time.perf_counter()
        first = geometry_a(
            case.problem,
            topology_result.layout,
            np.asarray(legalized.diagnostics["neural_rectangles"]),
            seed=args.seed + index,
            polish_budget_factor=args.a_polish_factor,
            shape_budget_factor=args.a_shape_factor,
        )
        first_metrics = metrics(case, first.layout)
        first_seconds = time.perf_counter() - started

        started = time.perf_counter()
        second = geometry_b(
            case.problem,
            topology_result.layout,
            reference=reference,
            operator_policy=policy,
            seed=args.seed + index,
        )
        second_metrics = metrics(case, second.layout)
        second_seconds = time.perf_counter() - started

        row = {
            "group": case.group,
            "blocks": case.blocks,
            "legalize_seconds": legalized.diagnostics["seconds"],
            "topology_seconds": topology_result.diagnostics["seconds"],
            "legalize": legal_metrics,
            "topology": topology_metrics,
            "geometry_a_direct": first_direct_metrics,
            "geometry_b_direct": second_direct_metrics,
            "geometry_a": first_metrics,
            "geometry_b": second_metrics,
            "geometry_a_direct_seconds": first_direct_seconds,
            "geometry_b_direct_seconds": second_direct_seconds,
            "geometry_a_seconds": first_seconds,
            "geometry_b_seconds": second_seconds,
            "legalize_diagnostics": {
                key: value for key, value in legalized.diagnostics.items()
                if key != "neural_rectangles"
            },
            "geometry_a_direct_diagnostics": first_direct.diagnostics,
            "geometry_b_direct_diagnostics": second_direct.diagnostics,
            "topology_diagnostics": topology_result.diagnostics,
            "geometry_a_diagnostics": first.diagnostics,
            "geometry_b_diagnostics": second.diagnostics,
        }
        rows.append(row)
        print(
            f"{case.blocks:3d} blocks  legalize={row['legalize']['cost']:.6f}  "
            f"topology={row['topology']['cost']:.6f}  "
            f"direct A/B={row['geometry_a_direct']['cost']:.6f}/{row['geometry_b_direct']['cost']:.6f}  "
            f"topology A/B={row['geometry_a']['cost']:.6f}/{row['geometry_b']['cost']:.6f}",
            flush=True,
        )

    names = (
        "legalize",
        "topology",
        "geometry_a_direct",
        "geometry_b_direct",
        "geometry_a",
        "geometry_b",
    )
    summary = {}
    for name in names:
        values = [row[name]["cost"] for row in rows]
        summary[name] = {
            "weighted": score_total(
                [{"blocks": row["blocks"], "value": row[name]["cost"]} for row in rows],
                "value",
            ),
            "mean": float(np.mean(values)),
            "feasible": sum(row[name]["feasible"] for row in rows),
            "soft": {
                key: sum(row[name][key] for row in rows)
                for key in ("boundary", "grouping", "mib")
            },
        }
    for name, baseline in (
        ("geometry_a_direct", "legalize"),
        ("geometry_b_direct", "legalize"),
        ("geometry_a", "topology"),
        ("geometry_b", "topology"),
    ):
        delta = np.array([row[name]["cost"] - row[baseline]["cost"] for row in rows])
        summary[name]["wins_ties_losses_vs_input"] = [
            int((delta < -1e-8).sum()),
            int((abs(delta) <= 1e-8).sum()),
            int((delta > 1e-8).sum()),
        ]
    ab_direct = np.array([
        row["geometry_a_direct"]["cost"] - row["geometry_b_direct"]["cost"] for row in rows
    ])
    ab_topology = np.array([
        row["geometry_a"]["cost"] - row["geometry_b"]["cost"] for row in rows
    ])
    report = {
        "cases": len(rows),
        "source": "audited_internal_validation",
        "scales": args.scales,
        "per_scale": args.per_scale,
        "seed": args.seed,
        "data_manifest_sha256": sha256(args.data / "manifest.json"),
        "split_audit_sha256": data.split_audit_sha256,
        "checkpoints": {
            "stage_one": sha256(STAGE_ONE_CHECKPOINT),
            "operator_q": sha256(OPERATOR_CHECKPOINT),
            "reference": sha256(REFERENCE_MODEL),
        },
        "topology_config": asdict(topology.config),
        "geometry_a_budget": {
            "polish_factor": args.a_polish_factor,
            "shape_factor": args.a_shape_factor,
        },
        "summary": summary,
        "geometry_a_vs_b_direct": [
            int((ab_direct < -1e-8).sum()),
            int((abs(ab_direct) <= 1e-8).sum()),
            int((ab_direct > 1e-8).sum()),
        ],
        "geometry_a_vs_b_topology": [
            int((ab_topology < -1e-8).sum()),
            int((abs(ab_topology) <= 1e-8).sum()),
            int((ab_topology > 1e-8).sum()),
        ],
        "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps(summary), flush=True)
    return 0 if all(item["feasible"] == len(rows) for item in summary.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
