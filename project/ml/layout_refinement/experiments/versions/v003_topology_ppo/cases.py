"""Legal synthetic fixtures and stage-one handoffs from audited internal training shards."""

from pathlib import Path
import sys

import numpy as np

from .search import InitialPlacement
from ..v001_lp_geometry.contracts import ProblemInput


def synthetic_case(n, seed):
    if n < 1:
        raise ValueError("synthetic fixture requires at least one block")
    rng = np.random.default_rng(seed)
    width, height = rng.integers(1, 4, (2, n))
    columns = int(np.ceil(np.sqrt(n)))
    cells = rng.permutation(n)
    layout = np.column_stack((4*(cells % columns), 4*(cells // columns), width, height)).astype(float)
    flags = np.zeros((n, 5), dtype=int)
    flags[0, 1] = 1
    flags[-1, 0] = 1
    flags[1:3, 3] = 1
    flags[1::4, 4] = 1
    if n >= 5:
        layout[3:5, 2:] = (2., 1.)
        flags[3:5, 2] = 1
    b2b = np.c_[rng.integers(n, size=(2*n, 2)), rng.uniform(.5, 2., 2*n)]
    pins = np.array([[0., 0.], [columns*4., columns*4.]])
    p2b = np.c_[rng.integers(2, size=n), np.arange(n), rng.uniform(.5, 1.5, n)]
    problem = ProblemInput(n, layout[:, 2:].prod(axis=1), b2b, p2b, pins, flags, layout)
    return problem, InitialPlacement(layout, dict(version="synthetic_grid/v1", seed=int(seed)))


class InternalCases:
    def __init__(self, root):
        import torch
        from project.ml.initial_placement.transformer_dataset import LayoutDataset
        from project.scripts.experiment_store import sha256
        torch.set_num_threads(2)
        repo = Path(__file__).resolve().parents[6]
        sys.path.insert(0, str(repo / "iccad2026contest"))
        from project.ml.initial_placement.experiments.versions.v020_refined_reference.my_optimizer import (
            CHECKPOINT, MyOptimizer,
        )
        self.data = LayoutDataset(root, "training")
        self.model = MyOptimizer()
        self.source = dict(version="v020_refined_reference",
                           checkpoint_sha256=sha256(CHECKPOINT),
                           split="training", split_audit_sha256=self.data.split_audit_sha256)

    def next(self, rng):
        from project.ml.initial_placement.transformer_dataset import allowed_geometry

        shard_id, index = self.data.indices[int(rng.integers(len(self.data)))]
        shard = self.data.shards[shard_id]
        block = shard[0][index]
        present = block[:, 0] > 0
        areas, flags = block[present, 0], block[present, 1:]
        known = allowed_geometry(shard[5][index][present][:, [2, 3, 0, 1]].float(), flags)
        args = (len(areas), areas, shard[1][index], shard[2][index], shard[3][index], flags, known)
        problem = ProblemInput.from_solve(*args)
        return problem, InitialPlacement(self.model.solve(*args), self.source)
