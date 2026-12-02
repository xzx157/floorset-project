"""Train a sizing-label finalist selector from collected real LP labels."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import (
    ECBL,
)
from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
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
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.genome import (
    decode_raw,
)
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.hypergraph import (
    HyperGraph,
)
from project.scripts.experiment_store import sha256

from .selector import FinalistSelector


def _read_labels(paths, groups):
    rows = {}
    for path in paths:
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["group"] not in groups:
                    continue
                topology = ECBL(
                    tuple(int(value) for value in row["topology"]["order"]),
                    tuple(int(value) for value in row["topology"]["direction"]),
                    tuple(int(value) for value in row["topology"]["cover"]),
                    int(row["topology"]["block_count"]),
                )
                key = (row["group"], repr(topology))
                if key not in rows:
                    rows[key] = (row, topology)
    return list(rows.values())


def _case_batches(rows, cases, reference_model, selector, candidate_window):
    batches = []
    for case in cases:
        group_rows = [
            (row, topology)
            for row, topology in rows
            if row["group"] == case.group
        ]
        group_rows = sorted(
            group_rows,
            key=lambda pair: float(pair[0]["raw_cost"]),
        )[:candidate_window]
        if not group_rows:
            continue
        sizes = case.initial.layout[:, 2:]
        reference_xy = case.initial.layout[:, :2]
        root_topology = (
            case.initial.topology
            if case.initial.topology is not None
            else ECBL.from_layout(case.initial.layout, extend_factor=2.)
        )
        root_layout = decode_raw(case.problem, root_topology, sizes, reference_xy)
        if root_layout is None:
            root_layout = case.initial.layout
        objective = CalibratedObjective(case.problem, reference_model)
        root_raw = float(objective.measure(root_layout)[0])
        layouts, topologies, raw_costs, targets = [], [], [], []
        for row, topology in group_rows:
            raw = decode_raw(case.problem, topology, sizes, reference_xy)
            if raw is None:
                continue
            layouts.append(raw)
            topologies.append(topology)
            raw_costs.append(float(row["raw_cost"]))
            targets.append(
                float(np.log(
                    max(float(row["sized_cost"]), 1e-12)
                    / max(float(row["root_sized_cost"]), 1e-12)
                ))
            )
        if not layouts:
            continue
        graph = HyperGraph.from_problem(case.problem)
        with torch.no_grad():
            _, root_global = selector.backbone.encode(
                graph,
                case.problem,
                [root_layout],
                [root_topology],
            )
            _, candidate_global = selector.backbone.encode(
                graph,
                case.problem,
                layouts,
                topologies,
            )
        batches.append(
            dict(
                case=case,
                root_layout=root_layout,
                root_topology=root_topology,
                root_raw=root_raw,
                layouts=layouts,
                topologies=topologies,
                raw_costs=np.asarray(raw_costs, dtype=np.float64),
                targets=torch.tensor(targets, dtype=torch.float32),
                root_global=root_global,
                candidate_global=candidate_global,
            )
        )
    return batches


def _loss(selector, batch, listwise_weight):
    scores = selector.score_embeddings(
        batch["root_global"],
        batch["candidate_global"],
        batch["raw_costs"],
        batch["root_raw"],
    )
    targets = batch["targets"]
    regression = nn.functional.mse_loss(scores, targets)
    best = int(torch.argmin(targets))
    listwise = nn.functional.cross_entropy(
        (-scores).unsqueeze(0),
        torch.tensor([best]),
    )
    return regression + listwise_weight * listwise, regression, listwise


def _ranking_metrics(selector, batches):
    top1, top3, top5, ranks = [], [], [], []
    with torch.no_grad():
        for batch in batches:
            scores = selector.score_embeddings(
                batch["root_global"],
                batch["candidate_global"],
                batch["raw_costs"],
                batch["root_raw"],
            ).detach().cpu().numpy()
            targets = batch["targets"].detach().cpu().numpy()
            order = np.argsort(scores, kind="stable")
            best = int(np.argmin(targets))
            ranks.append(int(np.flatnonzero(order == best)[0]))
            top1.append(float(order[0] == best))
            top3.append(float(best in order[:3]))
            top5.append(float(best in order[:5]))
    return dict(
        groups=len(batches),
        top1=float(np.mean(top1)),
        top3=float(np.mean(top3)),
        top5=float(np.mean(top5)),
        mean_best_rank=float(np.mean(ranks)),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, nargs="+", required=True)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--init-policy", type=Path, required=True)
    parser.add_argument("--split", choices=("training", "validation"), default="training")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--sample-seed", type=int, default=20261310)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--candidate-window", type=int, default=12)
    parser.add_argument("--listwise-weight", type=float, default=.5)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=20261320)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.per_scale < 1 or args.epochs < 1 or args.candidate_window < 1:
        parser.error("per-scale, epochs and candidate-window must be positive")
    if args.listwise_weight < 0 or args.learning_rate <= 0:
        parser.error("loss and learning-rate values are invalid")
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new checkpoint inside project/")
    torch.manual_seed(args.seed)
    selector = FinalistSelector.from_action_policy(args.init_policy)
    for parameter in selector.backbone.parameters():
        parameter.requires_grad_(False)
    selector.backbone.eval()
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.sample_seed,
    )
    materialized = []
    for position in range(len(cases)):
        try:
            materialized.append(
                cases.case_at(
                    position,
                    np.random.default_rng(args.sample_seed + position),
                )
            )
        except RejectedCase:
            continue
    groups = {case.group for case in materialized}
    rows = _read_labels(args.labels, groups)
    reference_model = load_reference_model(args.reference_model)
    batches = _case_batches(
        rows,
        materialized,
        reference_model,
        selector,
        args.candidate_window,
    )
    if not batches:
        raise RuntimeError("no usable finalist labels matched the selected cases")
    optimizer = torch.optim.AdamW(
        [parameter for parameter in selector.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    selector.train()
    selector.backbone.eval()
    started = time.perf_counter()
    history = []
    for epoch in range(args.epochs):
        order = np.random.default_rng(args.seed + epoch).permutation(len(batches))
        regressions, listwises, losses = [], [], []
        for index in order:
            batch = batches[int(index)]
            loss, regression, listwise = _loss(
                selector,
                batch,
                args.listwise_weight,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(selector.parameters(), 5.)
            optimizer.step()
            losses.append(float(loss.detach()))
            regressions.append(float(regression.detach()))
            listwises.append(float(listwise.detach()))
        history.append(
            dict(
                epoch=epoch,
                loss=float(np.mean(losses)),
                regression=float(np.mean(regressions)),
                listwise=float(np.mean(listwises)),
            )
        )
    selector.eval()
    metrics = _ranking_metrics(selector, batches)
    selector.metadata = dict(
        role="finalist_selector",
        labels=[str(path) for path in args.labels],
        training_groups=len(batches),
        labels_used=sum(len(batch["layouts"]) for batch in batches),
        ranking_metrics=metrics,
        epochs=args.epochs,
        candidate_window=args.candidate_window,
        listwise_weight=args.listwise_weight,
        backbone_frozen=True,
        score_parameterization="log_raw_ratio_plus_sizing_correction",
        init_policy_sha256=sha256(args.init_policy),
        source=dict(
            reference_model_sha256=sha256(args.reference_model),
            split=args.split,
        ),
    )
    selector.save(output)
    report = dict(
        checkpoint=output.relative_to(PROJECT).as_posix(),
        checkpoint_sha256=sha256(output),
        elapsed_seconds=time.perf_counter() - started,
        groups=len(batches),
        labels=sum(len(batch["layouts"]) for batch in batches),
        ranking_metrics=metrics,
        history=history,
        metadata=selector.metadata,
    )
    report_path = output.with_suffix(".json")
    if report_path.exists():
        raise ValueError("refusing to overwrite finalist training report")
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
