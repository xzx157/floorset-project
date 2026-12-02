"""Collect v032 context-rank groups whose labels are final A geometry costs."""

from dataclasses import dataclass
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import (
    GuidedSearchConfig,
)
from project.ml.layout_refinement.experiments.versions.v018_graph_ppo.rollout import graph_rollout
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    load_reference_model,
    load_reference_policy,
    official_metrics,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
)
from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.environment import (
    CrossMenuEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.guide import (
    CrossMenuGuide,
)
from project.ml.layout_refinement.experiments.versions.v028_cache_oracle.basket import (
    unique_geometries,
)
from project.ml.layout_refinement.experiments.versions.v052_legalize_topology_geometry_ab.pipeline import (
    REFERENCE_MODEL,
    TransformerLegalizer,
    geometry_a,
)
from project.ml.layout_refinement.experiments.versions.v053_topology_a_ranker.collection import (
    build_case,
    selected_cases,
)


@dataclass(frozen=True)
class CollectionConfig:
    basket_size: int = 12
    raw_guard: int = 6
    fast_scores: int = 1024
    proposals: int = 32
    geometry_seconds: float = .5
    per_call_seconds: float = .08
    feature_period: int = 8
    polish_factor: float = .0004
    shape_factor: float = .0015


def actor_policy():
    parent, parent_sha256 = load_reference_policy()
    policy = Policy.from_v2(parent)
    return policy, parent_sha256


def _basket(nodes, size, raw_guard, seed):
    ordered = list(nodes)
    rng = np.random.default_rng(seed)
    chosen = ordered[:min(raw_guard, size)]
    remaining = ordered[len(chosen):]
    if remaining and len(chosen) < size:
        indices = rng.choice(
            len(remaining),
            min(size - len(chosen), len(remaining)),
            replace=False,
        )
        chosen.extend(remaining[int(index)] for index in sorted(indices))
    return chosen


def collect(root, split, scales, per_scale, seed, *, transformer,
            config=CollectionConfig()):
    data, selected = selected_cases(root, split, scales, per_scale, seed)
    policy, parent_sha256 = actor_policy()
    reference = load_reference_model(REFERENCE_MODEL)
    groups, records = [], []
    for ordinal, (shard_id, index) in enumerate(selected):
        case, inputs = build_case(data, shard_id, index)
        legalized = transformer.solve(*inputs)
        root_a = geometry_a(
            case.problem,
            legalized.layout,
            legalized.diagnostics["neural_rectangles"],
            seed=seed + ordinal,
            polish_budget_factor=config.polish_factor,
            shape_budget_factor=config.shape_factor,
        )
        root_cost = float(official_metrics(case, root_a.layout).cost)
        guide = CrossMenuGuide(
            policy,
            reference,
            actor_slots=0,
            config=GuidedSearchConfig(use_policy=False, use_prediction=False, finalists=6),
        )
        guide.annealing = AnnealingConfig(
            proposals=config.proposals,
            lp_trials=4,
        )
        started = time.perf_counter()
        try:
            env = CrossMenuEnvironment(
                case.problem,
                np.asarray(legalized.layout, dtype=np.float64),
                guide.geometry_config.extend_factor,
                reference,
                max_depth=guide.config.max_depth,
                feature_period=config.feature_period,
            )
        except (ValueError, RuntimeError) as error:
            records.append({"group": case.group, "blocks": case.blocks, "skipped": str(error)})
            continue
        env.set_baseline(np.asarray(legalized.layout, dtype=np.float64))
        _, graph = graph_rollout(
            env,
            guide,
            config.fast_scores,
            np.random.default_rng(seed + ordinal),
            stochastic=False,
            proposal_seed=seed + ordinal,
        )
        ordered = [
            node for node in unique_geometries(env)
            if node is not env.root and hasattr(node, "actor_features")
        ]
        if len(ordered) < 2:
            records.append({"group": case.group, "blocks": case.blocks, "skipped": "insufficient actors"})
            continue
        selected_nodes = _basket(ordered, config.basket_size, config.raw_guard, seed + ordinal)
        all_rank = {repr(node.topology): rank for rank, node in enumerate(ordered)}
        costs = []
        label_seconds = 0.
        for node in selected_nodes:
            began = time.perf_counter()
            result = geometry_a(
                case.problem,
                node.raw,
                legalized.diagnostics["neural_rectangles"],
                seed=seed + ordinal,
                polish_budget_factor=config.polish_factor,
                shape_budget_factor=config.shape_factor,
            )
            label_seconds += time.perf_counter() - began
            costs.append(float(official_metrics(case, result.layout).cost))
        group = dict(
            group=case.group,
            blocks=case.blocks,
            root_cost=root_cost,
            features=np.stack([node.actor_features for node in selected_nodes]),
            raw_costs=np.asarray([node.raw_cost for node in selected_nodes], dtype=np.float64),
            raw_ranks=np.asarray([all_rank[repr(node.topology)] for node in selected_nodes], dtype=np.int64),
            cache_sizes=np.full(len(selected_nodes), len(ordered), dtype=np.int64),
            depths=np.asarray([node.depth for node in selected_nodes], dtype=np.int64),
            origins=[node.origin for node in selected_nodes],
            costs=np.asarray(costs, dtype=np.float64),
        )
        groups.append(group)
        records.append({
            "group": case.group,
            "blocks": case.blocks,
            "candidates": len(selected_nodes),
            "cache_candidates": len(ordered),
            "root_cost": root_cost,
            "raw_best": float(group["raw_costs"].min()),
            "a_min": float(group["costs"].min()),
            "a_max": float(group["costs"].max()),
            "search_seconds": time.perf_counter() - started - label_seconds,
            "label_seconds": label_seconds,
            "graph": graph,
        })
        print(
            f"{split} {case.blocks:3d} blocks {case.group}  "
            f"pool={len(selected_nodes)}  root={root_cost:.6f}  "
            f"A=[{group['costs'].min():.6f},{group['costs'].max():.6f}]  "
            f"labels={label_seconds:.2f}s",
            flush=True,
        )
    if not groups:
        raise ValueError(f"no A-labelled context groups for {split}")
    return groups, records, data.split_audit_sha256, policy, parent_sha256


def save_groups(path, groups):
    offsets = np.cumsum([0] + [len(group["costs"]) for group in groups])
    np.savez_compressed(
        path,
        features=np.concatenate([group["features"] for group in groups]),
        raw_costs=np.concatenate([group["raw_costs"] for group in groups]),
        raw_ranks=np.concatenate([group["raw_ranks"] for group in groups]),
        cache_sizes=np.concatenate([group["cache_sizes"] for group in groups]),
        depths=np.concatenate([group["depths"] for group in groups]),
        costs=np.concatenate([group["costs"] for group in groups]),
        root_costs=np.asarray([group["root_cost"] for group in groups]),
        blocks=np.asarray([group["blocks"] for group in groups], dtype=np.int64),
        offsets=offsets,
    )


def load_groups(path):
    with np.load(path, allow_pickle=False) as archive:
        values = {key: archive[key].copy() for key in archive.files}
    groups = []
    for i in range(len(values["offsets"]) - 1):
        start, stop = int(values["offsets"][i]), int(values["offsets"][i + 1])
        groups.append(dict(
            group=f"saved:{i}",
            blocks=int(values["blocks"][i]),
            root_cost=float(values["root_costs"][i]),
            features=values["features"][start:stop],
            raw_costs=values["raw_costs"][start:stop],
            raw_ranks=values["raw_ranks"][start:stop],
            cache_sizes=values["cache_sizes"][start:stop],
            depths=values["depths"][start:stop],
            origins=["saved"] * (stop - start),
            costs=values["costs"][start:stop],
        ))
    return groups
