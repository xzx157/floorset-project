"""Reuse the GroupFlow handoff with a bounded on-demand shard cache."""

from pathlib import Path
import sys

import torch

from project.ml.initial_placement.transformer_dataset import LayoutDataset
from project.scripts.experiment_store import sha256
from ..v005_groupflow_training.cases import GroupFlowCases


class LazyGroupFlowCases(GroupFlowCases):
    def __init__(self, root, split):
        torch.set_num_threads(2)
        repo = Path(__file__).resolve().parents[6]
        sys.path.insert(0, str(repo / "iccad2026contest"))
        from project.traditional.experiments.versions.v002_groupflow import my_optimizer

        self.data = LayoutDataset(root, split, preload=False)
        self.optimizer = my_optimizer.MyOptimizer()
        self.source = {
            "version": "v002_groupflow",
            "optimizer_sha256": sha256(Path(my_optimizer.__file__)),
            "split": split,
            "split_audit_sha256": self.data.split_audit_sha256,
        }
