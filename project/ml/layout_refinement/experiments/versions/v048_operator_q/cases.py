"""Sample audited internal shards and build the deployment-style initial placement."""

from dataclasses import dataclass
from pathlib import Path
import sys
import time

import numpy as np

from project.ml.initial_placement.transformer_dataset import LayoutDataset, allowed_geometry
from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.search import InitialPlacement
from project.scripts.experiment_store import sha256

from ..v020_reference_graph_ppo.cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, REPO

contest = str(REPO / "iccad2026contest")
if contest not in sys.path:
    sys.path.insert(0, contest)
from project.traditional.experiments.versions.v002_groupflow import my_optimizer as groupflow


SCALES = (21, 29, 40, 50, 60, 70, 80, 90, 101, 110, 115, 120)


@dataclass(frozen=True)
class Case:
    group: str
    blocks: int
    problem: ProblemInput
    initial: InitialPlacement
    initial_seconds: float
    target_metrics: np.ndarray | None


def solve_inputs(shard, index):
    block = shard[0][index]
    present = block[:, 0] > 0
    areas, flags = block[present, 0], block[present, 1:]
    target = shard[5][index][present][:, [2, 3, 0, 1]].float()
    known = allowed_geometry(target, flags)
    return len(areas), areas, shard[1][index], shard[2][index], shard[3][index], flags, known


class InternalCases:
    def __init__(self, data, split, scales, per_scale, seed):
        self.dataset = LayoutDataset(data, split, preload=False)
        self.groupflow = groupflow.MyOptimizer()
        self.source = {
            "initial": "v002_groupflow", "initial_sha256": sha256(Path(groupflow.__file__)),
            "split": split, "split_audit_sha256": self.dataset.split_audit_sha256,
            "dataset_manifest_sha256": sha256(Path(data) / "manifest.json"),
        }
        self.with_reference = split == "validation"
        pools = {n: [] for n in scales}
        for shard, index in self.dataset.indices:
            n = self.dataset.records[shard]["blocks"]
            if n in pools:
                pools[n].append((shard, index))
        rng = np.random.default_rng(seed)
        self.selected = []
        for n, pool in sorted(pools.items()):
            if len(pool) < per_scale:
                raise ValueError(f"insufficient audited layouts for {n} blocks in {split}")
            self.selected.extend(pool[offset] for offset in rng.choice(len(pool), per_scale, replace=False))
        self.selected.sort()  # Read each original shard once.

    def __iter__(self):
        for shard_id, index in self.selected:
            shard = self.dataset.shards[shard_id]
            args = solve_inputs(shard, index)
            started = time.perf_counter()
            layout = np.asarray(self.groupflow.solve(*args), dtype=np.float64)
            initial = InitialPlacement(layout, self.source)
            problem = ProblemInput.from_solve(*args)
            initial_seconds = time.perf_counter() - started
            group = f"{self.dataset.records[shard_id]['sha256'][:16]}:{index}"
            metrics = shard[6][index].numpy().copy() if self.with_reference else None
            yield Case(group, problem.block_count, problem, initial, initial_seconds, metrics)
