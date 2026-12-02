"""Reference-only graph PPO runtime and exact evaluation helpers."""

from dataclasses import dataclass, replace
import hashlib
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig,
)
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import (
    Policy,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.environment import (
    CalibratedEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import (
    REFERENCE_FEATURES,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.models import (
    Regressor,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import (
    GuidedSearchConfig,
    GuidedTopologyRefiner,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.sizing import (
    evaluate_sizes,
)
from project.ml.layout_refinement.experiments.versions.v002_fixed_rooms.checks import (
    check_layout,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ppo import (
    Policy as LegacyPolicy,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import (
    SearchConfig,
)
from project.scripts.experiment_store import sha256

from .cases import REFERENCE_ACTOR, REFERENCE_MODEL, REPO

CONTEST_PATH = REPO / "iccad2026contest"
if str(CONTEST_PATH) not in sys.path:
    sys.path.insert(0, str(CONTEST_PATH))

from iccad2026_evaluate import compute_total_score, evaluate_solution


def load_reference_policy(path=REFERENCE_ACTOR):
    """Load the reference-only v1 actor and explicitly migrate it to v2."""
    path = Path(path)
    legacy = LegacyPolicy.load(path)
    if legacy.metadata.get("initial_source") != "reference":
        raise ValueError("graph PPO pretraining requires a reference-only parent")
    if legacy.metadata.get("source", {}).get("version") != "floorset_lite_reference":
        raise ValueError("unexpected parent dataset source")
    return Policy.from_legacy(legacy), sha256(path)


def load_reference_model(path=REFERENCE_MODEL):
    return Regressor.load(path, REFERENCE_FEATURES, "reference")


def make_guide(policy, reference_model, *, use_policy=True, finalists=6):
    search = SearchConfig(**policy.metadata.get("search_config", {}))
    annealing = AnnealingConfig(**policy.metadata.get("annealing_config", {}))
    config = GuidedSearchConfig(use_prediction=False, use_policy=use_policy, finalists=finalists)
    return GuidedTopologyRefiner(
        policy,
        reference_model,
        None,
        config,
        geometry_config=search,
        annealing=annealing,
    )


def topology_seed(base_seed, topology):
    digest = hashlib.sha256(repr(topology).encode()).digest()
    value = int.from_bytes(digest[:8], "little")
    return int((int(base_seed) + value) % (2**31 - 1))


@dataclass
class PreparedCase:
    case: object
    env: CalibratedEnvironment
    baseline_layout: np.ndarray
    baseline_cost: float
    baseline_official: float
    initial_record: dict


def official_metrics(case, layout):
    """Evaluate a layout with the official R=1 evaluator for audit only."""
    problem = case.problem
    positions = np.asarray(layout, dtype=float).reshape(-1, 4).tolist()
    metrics = np.asarray(case.target_metrics, dtype=float).reshape(-1)
    baseline = {
        "area_baseline": float(metrics[0]),
        "hpwl_baseline": float(metrics[-2] + metrics[-1]),
    }
    result = evaluate_solution(
        {"positions": positions, "runtime": 1.0},
        baseline,
        torch.tensor(np.array(problem.constraints, copy=True)),
        torch.tensor(np.array(problem.b2b_connectivity, copy=True)),
        torch.tensor(np.array(problem.p2b_connectivity, copy=True)),
        torch.tensor(np.array(problem.pins_pos, copy=True)),
        torch.tensor(np.array(problem.area_targets, copy=True)),
        torch.tensor(np.array(problem.target_positions, copy=True)),
        median_runtime=1.0,
    )
    return result


def make_environment(case, guide):
    return CalibratedEnvironment(
        case.problem,
        case.initial.layout,
        guide.geometry_config.extend_factor,
        guide.reference_model,
    )


def evaluate_node(
    case,
    env,
    guide,
    node,
    *,
    base_seed=0,
    geometry_seconds=120.0,
    per_call_seconds=1.0,
    lp_limit=16,
    annealing=None,
    include_official=True,
):
    """Fully evaluate one topology with topology-specific sizing seeds."""
    seed = topology_seed(base_seed, node.topology)
    key = (repr(node.topology), seed, lp_limit)
    if key in case.cache:
        cached = dict(case.cache[key])
        cached["cached"] = True
        cached["new_lp_calls"] = 0
        cached["new_size_trials"] = 0
        return cached
    started = time.perf_counter()
    deadline = started + float(geometry_seconds)
    outcome = evaluate_sizes(
        env,
        env.state(node),
        guide.geometry_config,
        guide.annealing if annealing is None else annealing,
        int(lp_limit),
        deadline,
        float(per_call_seconds),
        seed,
    )
    layout = None
    cost = math.inf
    official = None
    feasible = False
    if outcome.layout is not None and check_layout(case.problem, outcome.layout).is_feasible:
        layout = np.asarray(outcome.layout, dtype=float).copy()
        cost = float(env.objective.measure(layout)[0])
        if include_official:
            scored = official_metrics(case, layout)
            official = float(scored.cost)
            feasible = bool(scored.is_feasible)
        else:
            feasible = True
    record = dict(
        topology=repr(node.topology),
        depth=int(node.depth),
        origin=getattr(node, "origin", "unknown"),
        raw_cost=float(node.raw_cost),
        cost=float(cost),
        official_cost=official,
        feasible=feasible,
        lp_calls=int(outcome.lp_calls),
        size_trials=int(outcome.trials),
        failures=dict(outcome.failure_reasons),
        seconds=float(time.perf_counter() - started),
        layout=None if layout is None else layout.tolist(),
        cached=False,
        new_lp_calls=int(outcome.lp_calls),
        new_size_trials=int(outcome.trials),
    )
    case.cache[key] = record
    return record


def prepare_case(case, guide, *, base_seed=0, **kwargs):
    env = make_environment(case, guide)
    record = evaluate_node(
        case,
        env,
        guide,
        env.root,
        base_seed=base_seed,
        **kwargs,
    )
    if record["layout"] is None:
        baseline_layout = np.asarray(case.initial.layout, dtype=float).copy()
        baseline_cost = float(env.objective.measure(baseline_layout)[0])
        baseline_official = (
            float(official_metrics(case, baseline_layout).cost)
            if kwargs.get("include_official", True)
            else None
        )
    else:
        baseline_layout = np.asarray(record["layout"], dtype=float)
        baseline_cost = float(record["cost"])
        baseline_official = (
            float(record["official_cost"])
            if record["official_cost"] is not None
            else None
        )
    env.set_baseline(baseline_layout)
    return PreparedCase(
        case=case,
        env=env,
        baseline_layout=baseline_layout,
        baseline_cost=baseline_cost,
        baseline_official=baseline_official,
        initial_record=record,
    )


def score_total(rows, key):
    return float(
        compute_total_score(
            [float(row[key]) for row in rows],
            [int(row["blocks"]) for row in rows],
        )
    )


def with_annealing(guide, *, proposals, lp_trials):
    guide.annealing = replace(
        guide.annealing,
        proposals=int(proposals),
        lp_trials=int(lp_trials),
    )
    return guide
