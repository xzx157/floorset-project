"""Collect topology candidates and their true final v020-geometry costs."""

from dataclasses import dataclass
import time
from pathlib import Path

import numpy as np

from project.ml.initial_placement.transformer_dataset import LayoutDataset
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    official_metrics,
)
from project.ml.layout_refinement.experiments.versions.v048_operator_q.cases import Case, solve_inputs
from project.ml.layout_refinement.geometry import ProblemInput

from ..v011_guided_topology.environment import GuidedEnvironment
from ..v052_legalize_topology_geometry_ab.pipeline import (
    TransformerLegalizer,
    geometry_a,
)
from ..v003_topology_ppo.ecbl import Incompatible


ORIGINS = ("initial", "guided_swap", "swap", "swap_fb", "turn", "grow", "shrink")
SNAPSHOT_NAMES = (
    "log_blocks",
    "log_extent_x",
    "log_extent_y",
    "log_extent_area",
    "log_wire_ratio",
    "boundary_fraction",
    "anchored_fraction",
    "room_overhead",
    "phase",
    "boundary_relative",
    "grouping_relative",
    "mib_relative",
    "violation_relative",
)
FEATURE_NAMES = SNAPSHOT_NAMES + (
    "log_raw_cost",
    "raw_rank",
    "raw_gap_to_best",
    "raw_gap_to_root",
    "depth_fraction",
    "boundary_miss_fraction",
    *tuple(f"origin_{name}" for name in ORIGINS),
)
RAW_COST_INDEX = FEATURE_NAMES.index("log_raw_cost")
ROOT_FEATURE_INDEX = FEATURE_NAMES.index("origin_initial")


@dataclass
class CandidateGroup:
    group: str
    blocks: int
    features: np.ndarray
    costs: np.ndarray
    raw_costs: np.ndarray
    root_index: int
    layouts: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class CollectionConfig:
    pool_size: int = 12
    raw_top: int = 8


def selected_cases(root, split, scales, per_scale, seed):
    data = LayoutDataset(root, split, preload=False)
    pools = {blocks: [] for blocks in scales}
    for shard, index in data.indices:
        blocks = data.records[shard]["blocks"]
        if blocks in pools:
            pools[blocks].append((shard, index))
    rng = np.random.default_rng(seed)
    selected = []
    for blocks, pool in pools.items():
        if len(pool) < per_scale:
            raise ValueError(f"insufficient audited {split} layouts for {blocks} blocks")
        selected.extend(pool[i] for i in rng.choice(len(pool), per_scale, replace=False))
    selected.sort()
    return data, selected


def build_case(data, shard_id, index):
    record = data.records[shard_id]
    shard = data.shards[shard_id]
    inputs = solve_inputs(shard, index)
    problem = ProblemInput.from_solve(*inputs)
    case = Case(
        f"{record['sha256'][:16]}:{index}",
        problem.block_count,
        problem,
        None,
        0.,
        shard[6][index].numpy().copy(),
    )
    return case, inputs


def explore(problem, legal_layout, config, seed):
    started = time.perf_counter()
    try:
        env = GuidedEnvironment(problem, legal_layout, config.extend_factor)
    except (Incompatible, ValueError) as error:
        return None, {"error": str(error), "seconds": time.perf_counter() - started}
    deadline = started + config.max_seconds
    rng = np.random.default_rng(seed)
    frontier = {env.root.topology: env.root}
    expansions = 0
    while frontier and expansions < config.expansions:
        if time.perf_counter() >= deadline:
            break
        parent = min(frontier.values(), key=lambda node: (node.snapshot.cost, node.depth))
        frontier.pop(parent.topology, None)
        expansions += 1
        candidates, _ = env.candidates(
            parent,
            config.candidate_pool,
            config.guided_swaps,
            config.max_topology_trials,
            config.max_fast_scores,
            rng,
            lambda: time.perf_counter() >= deadline,
        )
        for node in sorted(candidates, key=lambda item: item.snapshot.cost)[
                :config.children_per_expansion]:
            frontier[node.topology] = node
        if len(frontier) > config.frontier_limit:
            keep = sorted(frontier.values(), key=lambda node: node.snapshot.cost)
            frontier = {node.topology: node for node in keep[:config.frontier_limit]}
    diagnostics = {
        "expansions": expansions,
        "unique_topologies": len(env.cache),
        "topology_trials": env.counts["topology_trials"],
        "fast_scores": env.counts["fast_scores"],
        "seconds": time.perf_counter() - started,
    }
    return env, diagnostics


def select_nodes(env, pool_size, raw_top):
    ordered = sorted(env.cache.values(), key=lambda node: node.snapshot.cost)
    chosen = ordered[:min(raw_top, pool_size)]
    if env.root not in chosen:
        chosen.append(env.root)
    remaining = [node for node in ordered if node not in chosen]
    while remaining and len(chosen) < pool_size:
        position = int(round((len(chosen) - raw_top) /
                             max(1, pool_size - raw_top - 1) * (len(remaining) - 1)))
        node = remaining.pop(min(max(position, 0), len(remaining) - 1))
        chosen.append(node)
    for node in ordered:
        if len(chosen) >= pool_size:
            break
        if node not in chosen:
            chosen.append(node)
    return chosen


def feature_matrix(nodes, root_cost):
    raw = np.asarray([node.snapshot.cost for node in nodes], dtype=np.float64)
    order = np.argsort(raw, kind="stable")
    ranks = np.empty(len(nodes), dtype=np.float64)
    ranks[order] = np.arange(len(nodes), dtype=np.float64)
    best = float(raw.min())
    denominator = max(1, len(nodes) - 1)
    max_depth = max(1, max(node.depth for node in nodes))
    rows = []
    origins = set(ORIGINS)
    for i, node in enumerate(nodes):
        if len(node.snapshot.features) != len(SNAPSHOT_NAMES):
            raise ValueError("topology snapshot schema changed")
        origin = node.origin if node.origin in origins else ""
        rows.append(np.concatenate((
            np.asarray(node.snapshot.features, dtype=np.float64),
            [
                np.log(max(raw[i], 1e-12)),
                ranks[i] / denominator,
                np.log(max(raw[i], 1e-12) / max(best, 1e-12)),
                np.log(max(raw[i], 1e-12) / max(root_cost, 1e-12)),
                node.depth / max_depth,
                float(node.snapshot.boundary_misses.mean()),
            ],
            np.asarray([origin == name for name in ORIGINS], dtype=np.float64),
        )))
    features = np.asarray(rows, dtype=np.float64)
    if features.shape[1] != len(FEATURE_NAMES) or not np.isfinite(features).all():
        raise ValueError("malformed topology ranking features")
    return features


def collect(root, split, scales, per_scale, seed, *, transformer, topology_config,
            collection_config, polish_budget_factor=.0008, shape_budget_factor=.006):
    data, selected = selected_cases(root, split, scales, per_scale, seed)
    groups, records = [], []
    for ordinal, (shard_id, index) in enumerate(selected):
        case, inputs = build_case(data, shard_id, index)
        legalized = transformer.solve(*inputs)
        env, search = explore(case.problem, legalized.layout, topology_config, seed + ordinal)
        if env is None:
            records.append({"group": case.group, "blocks": case.blocks, "skipped": search})
            continue
        nodes = select_nodes(
            env,
            collection_config.pool_size,
            collection_config.raw_top,
        )
        root_cost = float(env.root.snapshot.cost)
        features = feature_matrix(nodes, root_cost)
        costs, layouts = [], []
        label_seconds = 0.
        for node in nodes:
            started = time.perf_counter()
            result = geometry_a(
                case.problem,
                node.raw,
                legalized.diagnostics["neural_rectangles"],
                seed=seed + ordinal,
                polish_budget_factor=polish_budget_factor,
                shape_budget_factor=shape_budget_factor,
            )
            label_seconds += time.perf_counter() - started
            costs.append(float(official_metrics(case, result.layout).cost))
            layouts.append(result.layout)
        root_index = next(i for i, node in enumerate(nodes) if node is env.root)
        group = CandidateGroup(
            case.group,
            case.blocks,
            features,
            np.asarray(costs, dtype=np.float64),
            np.asarray([node.snapshot.cost for node in nodes], dtype=np.float64),
            root_index,
            tuple(layouts),
        )
        groups.append(group)
        record = {
            "group": case.group,
            "blocks": case.blocks,
            "candidates": len(nodes),
            "root_index": root_index,
            "legalize_seconds": legalized.diagnostics["seconds"],
            "label_seconds": label_seconds,
            **search,
        }
        records.append(record)
        print(
            f"{split} {case.blocks:3d} blocks {case.group}  "
            f"candidates={len(nodes)}  raw={group.raw_costs.min():.6f}  "
            f"A=[{group.costs.min():.6f},{group.costs.max():.6f}]  "
            f"labels={label_seconds:.2f}s",
            flush=True,
        )
    if not groups:
        raise ValueError(f"no labeled topology groups for {split}")
    return groups, records, data.split_audit_sha256


def load_saved_groups(path):
    with np.load(path, allow_pickle=False) as archive:
        features = archive["features"]
        costs = archive["costs"]
        raw_costs = archive["raw_costs"]
        offsets = archive["offsets"]
        blocks = archive["blocks"]
    groups = []
    for i in range(len(offsets) - 1):
        start, stop = int(offsets[i]), int(offsets[i + 1])
        group_features = features[start:stop]
        roots = np.flatnonzero(group_features[:, ROOT_FEATURE_INDEX] > .5)
        if len(roots) != 1:
            raise ValueError("saved topology group must contain exactly one root candidate")
        groups.append(CandidateGroup(
            f"saved:{i}",
            int(blocks[i]),
            group_features,
            costs[start:stop],
            raw_costs[start:stop],
            int(roots[0]),
            (),
        ))
    return groups
