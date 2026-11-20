"""Official entry point for stage 1, from constraints to legal placement."""

from pathlib import Path

import torch

from iccad2026_evaluate import FloorplanOptimizer

VERSION = Path(__file__).resolve().parent
CHECKPOINT = VERSION / "checkpoints/model.pt"

# The official evaluator loads this file directly without a package name.
if not __package__:
    __package__ = f"project.ml.initial_placement.experiments.versions.{VERSION.name}"

from .input import graph_inputs, prepare_geometry
from .model import CenterModel
from .output import decode_placement


class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        self.model = CenterModel()
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.inference_mode()
    def solve(self, block_count, area_targets, b2b_connectivity,
              p2b_connectivity, pins_pos, constraints, target_positions=None):
        if block_count == 0:
            return []
        areas, flags, known = prepare_geometry(
            block_count, area_targets, constraints, target_positions)
        features, adjacency, scale = graph_inputs(
            areas, b2b_connectivity.cpu(), p2b_connectivity.cpu(), pins_pos.cpu(),
            flags, known)
        normalized_centers = self.model(features, adjacency)
        placement = decode_placement(normalized_centers, scale, areas, flags, known)
        if self.verbose:
            print(f"Placed {block_count} blocks from predicted centers")
        return placement
