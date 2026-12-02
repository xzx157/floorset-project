"""Generate exact v020 starts from one audited internal split."""

from pathlib import Path
import time

import numpy as np

from project.ml.initial_placement.transformer_dataset import LayoutDataset
from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.search import InitialPlacement
from project.scripts.experiment_store import sha256

from ..v048_operator_q.cases import Case, DATA_ROOT, PROJECT, REFERENCE_MODEL, SCALES, solve_inputs
from project.ml.initial_placement.experiments.versions.v020_refined_reference.my_optimizer import (
    CHECKPOINT, MyOptimizer,
)


class V020Cases:
    def __init__(self, root, split, scales, per_scale, seed):
        self.data = LayoutDataset(root, split, preload=False)
        pools = {blocks: [] for blocks in scales}
        for shard, index in self.data.indices:
            blocks = self.data.records[shard]["blocks"]
            if blocks in pools:
                pools[blocks].append((shard, index))
        rng = np.random.default_rng(seed)
        self.selected = []
        for blocks, pool in pools.items():
            if len(pool) < per_scale:
                raise ValueError(f"insufficient audited {split} layouts for {blocks} modules")
            self.selected.extend(pool[i] for i in rng.choice(len(pool), per_scale, replace=False))
        self.selected.sort()
        start = time.perf_counter()
        self.solver = MyOptimizer()
        self.initialization_seconds = time.perf_counter() - start
        self.source = {
            "initial": "v020_refined_reference", "checkpoint_sha256": sha256(CHECKPOINT),
            "initial_entry_sha256": sha256(Path(CHECKPOINT).parent.parent / "my_optimizer.py"),
            "split": split, "device": str(self.solver.device),
            "manifest_sha256": sha256(root / "manifest.json"),
            "split_audit_sha256": self.data.split_audit_sha256,
        }

    def __iter__(self):
        for shard_id, index in self.selected:
            shard = self.data.shards[shard_id]
            inputs = solve_inputs(shard, index)
            started = time.perf_counter()
            layout = self.solver.solve(*inputs)
            problem = ProblemInput.from_solve(*inputs)
            seconds = time.perf_counter() - started
            initial = InitialPlacement(layout, self.source)
            group = f"{self.data.records[shard_id]['sha256'][:16]}:{index}"
            yield Case(group, problem.block_count, problem, initial, seconds,
                       shard[6][index].numpy().copy())
