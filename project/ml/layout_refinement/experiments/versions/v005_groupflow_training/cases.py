"""Audited FloorSet inputs with deterministic GroupFlow initial placements."""

from pathlib import Path
import sys

import torch

from project.ml.initial_placement.transformer_dataset import LayoutDataset, allowed_geometry
from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.search import InitialPlacement
from project.scripts.experiment_store import sha256


class GroupFlowCases:
    def __init__(self, root, split):
        torch.set_num_threads(2)
        repo = Path(__file__).resolve().parents[6]
        sys.path.insert(0, str(repo / "iccad2026contest"))
        from project.traditional.experiments.versions.v002_groupflow import my_optimizer

        self.data = LayoutDataset(root, split)
        self.optimizer = my_optimizer.MyOptimizer()
        self.source = {
            "version": "v002_groupflow",
            "optimizer_sha256": sha256(Path(my_optimizer.__file__)),
            "split": split,
            "split_audit_sha256": self.data.split_audit_sha256,
        }

    def solve_inputs(self, shard_id, index):
        shard = self.data.shards[shard_id]
        blocks = shard[0][index]
        present = blocks[:, 0] > 0
        areas, flags = blocks[present, 0], blocks[present, 1:]
        reference = shard[5][index][present][:, [2, 3, 0, 1]].float()
        known = allowed_geometry(reference, flags)
        args = (len(areas), areas, shard[1][index], shard[2][index], shard[3][index], flags, known)
        return args, reference

    def initial(self, args):
        return InitialPlacement(self.optimizer.solve(*args), self.source)

    def next(self, rng):
        shard_id, index = self.data.indices[int(rng.integers(len(self.data)))]
        args, _ = self.solve_inputs(shard_id, index)
        return ProblemInput.from_solve(*args), self.initial(args)
