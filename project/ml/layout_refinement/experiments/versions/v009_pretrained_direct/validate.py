"""Evaluate the reference-pretrained PPO from an input-only shelf layout."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from project.ml.initial_placement.transformer_dataset import LayoutDataset
from project.ml.layout_refinement.geometry import ProblemInput
from project.scripts.experiment_store import sha256
from ..v002_fixed_rooms.checks import check_layout
from ..v003_topology_ppo.ecbl import Decoder, ECBL, Incompatible
from ..v003_topology_ppo.ppo import Policy
from ..v003_topology_ppo.search import InitialPlacement, SearchConfig
from ..v005_groupflow_training.cases import GroupFlowCases
from ..v006_annealed_sizing.search import AnnealedTopologyRefiner
from ..v007_annealed_reward_ppo.checkpoint import load_refiner
from ..v008_sizing_first.topology_ablation import parse_ablation_args, run_ablation


def shelf_initial(problem, extend_factor):
    anchored = problem.constraints[:, 1] != 0
    rigid = problem.constraints[:, :2].any(axis=1)
    layout = np.zeros((problem.block_count, 4))
    layout[:, 2:] = np.sqrt(problem.area_targets)[:, None]
    layout[rigid, 2:] = problem.target_positions[rigid, 2:]
    layout[anchored] = problem.target_positions[anchored]
    target_span = np.sqrt(np.prod(layout[:, 2:], axis=1).sum())
    movable = np.flatnonzero(~anchored)

    candidates = []
    for across, up in ((0, 1), (1, 0)):
        packed = layout.copy()
        span = max(target_span, packed[:, across + 2].max(initial=0.))
        floor = (packed[anchored, up] + packed[anchored, up + 2]).max(initial=0.)
        cursor = height = 0.
        for i in sorted(movable, key=lambda i: -packed[i, up + 2]):
            width, depth = packed[i, across + 2], packed[i, up + 2]
            if cursor and cursor + width > span:
                floor += height
                cursor = height = 0.
            packed[i, across], packed[i, up] = cursor, floor
            cursor += width
            height = max(height, depth)
        try:
            topology = ECBL.from_layout(packed, extend_factor)
            rooms, decoded = Decoder(topology, problem).fixed_rooms(packed[:, 2:], packed[:, :2])
        except Incompatible:
            continue
        if check_layout(problem, decoded, rooms).is_feasible:
            extent = (decoded[:, :2] + decoded[:, 2:]).max(axis=0) - decoded[:, :2].min(axis=0)
            candidates.append((extent.prod(), decoded, topology, across))
    if not candidates:
        raise Incompatible("neither shelf orientation produced a legal ECBL start")
    _, decoded, topology, axis = min(candidates, key=lambda entry: entry[0])
    return InitialPlacement(decoded, dict(version="ecbl_shelves_v1", shelf_axis=axis), topology=topology)


class ShelfCases(GroupFlowCases):
    """Reuse audited solve inputs and independently construct the initial layout."""

    def __init__(self, root, extend_factor):
        torch.set_num_threads(2)
        repo = Path(__file__).resolve().parents[6]
        sys.path.insert(0, str(repo / "iccad2026contest"))
        self.data = LayoutDataset(root, "validation", preload=False)
        self.extend_factor = extend_factor
        self.source = dict(version="ecbl_shelves_v1", split="validation",
                           initializer_sha256=sha256(Path(__file__)),
                           split_audit_sha256=self.data.split_audit_sha256)

    def initial(self, args):
        return shelf_initial(ProblemInput.from_solve(*args), self.extend_factor)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizing-checkpoint", type=Path, required=True)
    args = parse_ablation_args(parser, argv)
    policy = Policy.load(args.checkpoint)
    config = SearchConfig(**policy.metadata["search_config"])
    annealing = load_refiner(args.sizing_checkpoint).annealing
    refiner = AnnealedTopologyRefiner(policy, config, annealing=annealing)
    run_ablation(args, refiner, ShelfCases(args.internal_data, config.extend_factor),
                 initial_label="shelf", sizing_checkpoint=args.sizing_checkpoint)


if __name__ == "__main__":
    main()
