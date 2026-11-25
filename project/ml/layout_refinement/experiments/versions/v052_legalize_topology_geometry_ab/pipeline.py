"""Shared legalize/topology pipeline followed by one of two geometry refiners."""

from dataclasses import asdict, dataclass
import os
import time
from pathlib import Path

import numpy as np
import torch

from project.scripts.experiment_store import sha256

from project.ml.initial_placement.experiments.versions.v020_refined_reference.continuous import (
    warmup as warmup_continuous,
)
from project.ml.initial_placement.experiments.versions.v020_refined_reference.input import (
    collate,
    encode,
)
from project.ml.initial_placement.experiments.versions.v020_refined_reference.legalize import legalize
from project.ml.initial_placement.experiments.versions.v020_refined_reference.model import (
    PlacementTransformer,
)
from project.ml.initial_placement.experiments.versions.v020_refined_reference.neighborhood import (
    refine as stage_one_neighborhood,
)
from project.ml.initial_placement.experiments.versions.v020_refined_reference.output import decode
from project.ml.initial_placement.experiments.versions.v020_refined_reference.polish import polish
from project.ml.initial_placement.experiments.versions.v020_refined_reference.scanline import (
    warmup as warmup_scanline,
)

from ..v003_topology_ppo.ecbl import Incompatible
from ..v011_guided_topology.environment import GuidedEnvironment
from ..v020_reference_graph_ppo.runtime import load_reference_model
from ..v048_operator_q.moves import warmup as warmup_operator
from ..v048_operator_q.policy import OperatorPolicy
from ..v048_operator_q.search import OperatorConfig, OperatorRefiner
from ..v050_residual_contacts.search import ContactConfig, ContactRefiner
from project.ml.layout_refinement.geometry import check_layout
from project.ml.layout_refinement.search import InitialPlacement


REPO = Path(__file__).resolve().parents[6]
PROJECT = REPO / "project"
INITIAL = PROJECT / "ml/initial_placement"
REFINEMENT = PROJECT / "ml/layout_refinement"
V020 = INITIAL / "experiments/versions/v020_refined_reference"
V048 = REFINEMENT / "experiments/versions/v048_operator_q"
REFERENCE_MODEL = REFINEMENT / "experiments/versions/v013_calibrated_quality/checkpoints/references_20261123.npz"
STAGE_ONE_CHECKPOINT = V020 / "checkpoints/model.pt"
OPERATOR_CHECKPOINT = V048 / "checkpoints/operator_q_20261125/model.pt"


@dataclass(frozen=True)
class TopologyConfig:
    expansions: int = 8
    frontier_limit: int = 16
    candidate_pool: int = 32
    guided_swaps: int = 16
    children_per_expansion: int = 8
    max_topology_trials: int = 512
    max_fast_scores: int = 256
    max_seconds: float = 0.5
    extend_factor: float = 2.
    seed: int = 0

    def __post_init__(self):
        counts = (
            self.expansions,
            self.frontier_limit,
            self.candidate_pool,
            self.guided_swaps,
            self.children_per_expansion,
            self.max_topology_trials,
            self.max_fast_scores,
            self.seed,
        )
        if any(type(value) is not int or value < 0 for value in counts):
            raise ValueError("invalid topology integer configuration")
        if min(self.frontier_limit, self.candidate_pool, self.children_per_expansion,
               self.max_fast_scores) < 1:
            raise ValueError("topology search requires nonempty frontiers and proposals")
        if not np.isfinite(self.max_seconds) or self.max_seconds < 0 or self.extend_factor <= 0:
            raise ValueError("invalid topology time or extension budget")


@dataclass(frozen=True)
class TopologyResult:
    layout: np.ndarray
    diagnostics: dict
    schema_version: str = "topology_screen/v1"


@dataclass(frozen=True)
class GeometryResult:
    layout: np.ndarray
    diagnostics: dict
    schema_version: str


class TransformerLegalizer:
    """Run only the Transformer and legalizer, excluding all v020 local geometry."""

    def __init__(self, checkpoint=STAGE_ONE_CHECKPOINT):
        self.checkpoint_path = Path(checkpoint)
        self.device = torch.device(os.environ.get("FLOORSET_DEVICE", "cpu"))
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        self.model = PlacementTransformer(checkpoint["config"]).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        self.checkpoint_sha256 = sha256(self.checkpoint_path)
        warmup_continuous()
        warmup_scanline()

    @torch.inference_mode()
    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        started = time.perf_counter()
        if block_count == 0:
            return GeometryResult(np.empty((0, 4)), {"seconds": 0.}, "legalize_only/v1")
        areas = area_targets[:block_count].cpu()
        flags = constraints[:block_count].cpu()
        rigid = (flags[:, :2] > 0).any(-1)
        if target_positions is None and rigid.any():
            raise ValueError("fixed/preplaced modules require target_positions")
        known = (target_positions[:block_count].cpu() if target_positions is not None
                 else areas.new_full((block_count, 4), -1))
        sample = encode(areas, b2b_connectivity, p2b_connectivity, pins_pos, flags, known)
        batch = {key: value.to(self.device) for key, value in collate([sample]).items()}
        prediction = self.model(batch)
        rectangles = decode(prediction, batch)[0].cpu().numpy() * float(sample["scale"])
        layout, diagnostics = legalize(
            rectangles,
            areas.numpy(),
            flags.numpy(),
            known.numpy(),
            prediction["directions"][0].cpu().numpy(),
            prediction["contacts"][0].cpu().numpy(),
            b2b_connectivity.cpu().numpy(),
            p2b_connectivity.cpu().numpy(),
            pins_pos.cpu().numpy(),
        )
        diagnostics.update(
            seconds=time.perf_counter() - started,
            checkpoint_sha256=self.checkpoint_sha256,
            neural_rectangles=rectangles.tolist(),
        )
        return GeometryResult(np.asarray(layout, dtype=np.float64), diagnostics, "legalize_only/v1")


class TopologyScreen:
    """Screen ECBL topology edits by the fast raw objective, without final sizing LP."""

    def __init__(self, config=TopologyConfig()):
        self.config = config

    def refine(self, problem, legal_layout):
        started = time.perf_counter()
        layout = np.asarray(legal_layout, dtype=np.float64).copy()
        diagnostics = {
            "config": asdict(self.config),
            "initial_cost": None,
            "best_cost": None,
            "changed": False,
            "expansions": 0,
            "topology_trials": 0,
            "fast_scores": 0,
            "seconds": 0.,
        }
        if not problem.block_count or not check_layout(problem, layout).is_feasible:
            diagnostics["seconds"] = time.perf_counter() - started
            return TopologyResult(layout, diagnostics)
        deadline = started + self.config.max_seconds
        try:
            env = GuidedEnvironment(problem, layout, self.config.extend_factor)
        except (Incompatible, ValueError) as error:
            diagnostics["error"] = str(error)
            diagnostics["seconds"] = time.perf_counter() - started
            return TopologyResult(layout, diagnostics)

        rng = np.random.default_rng(self.config.seed)
        frontier = {env.root.topology: env.root}
        diagnostics["initial_cost"] = float(env.root.snapshot.cost)
        while frontier and diagnostics["expansions"] < self.config.expansions:
            if time.perf_counter() >= deadline:
                break
            parent = min(frontier.values(), key=lambda node: (node.snapshot.cost, node.depth))
            frontier.pop(parent.topology, None)
            diagnostics["expansions"] += 1
            candidates, _ = env.candidates(
                parent,
                self.config.candidate_pool,
                self.config.guided_swaps,
                self.config.max_topology_trials,
                self.config.max_fast_scores,
                rng,
                lambda: time.perf_counter() >= deadline,
            )
            if not candidates:
                continue
            children = sorted(candidates, key=lambda node: node.snapshot.cost)
            for node in children[:self.config.children_per_expansion]:
                frontier[node.topology] = node
            if len(frontier) > self.config.frontier_limit:
                keep = sorted(frontier.values(), key=lambda node: node.snapshot.cost)
                frontier = {node.topology: node for node in keep[:self.config.frontier_limit]}

        best = min(env.cache.values(), key=lambda node: node.snapshot.cost)
        selected = np.asarray(best.raw, dtype=np.float64).copy()
        if check_layout(problem, selected).is_feasible:
            layout = selected
        diagnostics.update(
            best_cost=float(best.snapshot.cost),
            changed=not np.array_equal(layout, np.asarray(legal_layout, dtype=np.float64)),
            topology_trials=env.counts["topology_trials"],
            fast_scores=env.counts["fast_scores"],
            unique_topologies=len(env.cache),
            seconds=time.perf_counter() - started,
        )
        return TopologyResult(layout, diagnostics)


def geometry_a(
        problem,
        layout,
        neural_rectangles,
        *,
        seed=0,
        polish_budget_factor=.0008,
        shape_budget_factor=.006):
    """v020 geometry: fixed-shape QP followed by joint shape/frame neighborhood."""
    started = time.perf_counter()
    n = problem.block_count
    areas = problem.area_targets
    flags = problem.constraints
    known = problem.target_positions
    b2b, p2b, pins = problem.b2b_connectivity, problem.p2b_connectivity, problem.pins_pos
    polished, polish_diagnostics = polish(
        np.asarray(layout, dtype=np.float64),
        areas,
        flags,
        known,
        b2b,
        p2b,
        pins,
        polish_budget_factor * n,
    )
    refined, neighborhood_diagnostics = stage_one_neighborhood(
        polished,
        areas,
        flags,
        known,
        b2b,
        p2b,
        pins,
        shape_budget_factor * n,
        neural_rectangles=np.asarray(neural_rectangles, dtype=np.float64),
    )
    elapsed = time.perf_counter() - started
    return GeometryResult(
        np.asarray(refined, dtype=np.float64),
        {
            "polish": polish_diagnostics,
            "neighborhood": neighborhood_diagnostics,
            "polish_budget_factor": polish_budget_factor,
            "shape_budget_factor": shape_budget_factor,
            "seconds": elapsed,
        },
        "stage_one_geometry/v1",
    )


def geometry_b(problem, layout, *, reference, operator_policy, seed=0):
    """v048 operator search followed by v050 residual-contact repair."""
    started = time.perf_counter()
    source = {
        "version": "v052_legalize_topology_geometry_ab",
        "topology_schema": "topology_screen/v1",
    }
    operator = OperatorRefiner(reference, operator_policy).refine(
        problem,
        InitialPlacement(np.asarray(layout, dtype=np.float64), source),
        OperatorConfig(),
        seed=seed,
    )
    contact = ContactRefiner(reference).refine(
        problem,
        InitialPlacement(operator.layout, source),
        ContactConfig(),
    )
    elapsed = time.perf_counter() - started
    return GeometryResult(
        np.asarray(contact.layout, dtype=np.float64),
        {
            "operator": operator.diagnostics,
            "contact": contact.diagnostics,
            "seconds": elapsed,
        },
        "stage_two_geometry/v1",
    )


def load_stage_two():
    warmup_operator()
    reference = load_reference_model(REFERENCE_MODEL)
    policy = OperatorPolicy.load(OPERATOR_CHECKPOINT)
    return reference, policy
