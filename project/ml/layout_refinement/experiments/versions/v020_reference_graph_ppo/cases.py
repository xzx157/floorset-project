"""Reference-only legal starts for graph PPO pretraining.

The original FloorSet-Lite shards contain input problems and target layouts,
but no same-instance initial/worse layouts or search trajectories.  Every
training state here is created by legal ECBL perturbation of a target layout.
GroupFlow is intentionally not imported or instantiated.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from project.ml.initial_placement.transformer_dataset import (
    LayoutDataset,
    allowed_geometry,
)
from project.scripts.experiment_store import sha256

from ..v001_lp_geometry.contracts import ProblemInput
from ..v003_topology_ppo.search import InitialPlacement
from ..v004_floorset_training.cases import RejectedCase, perturb_reference


PROJECT = Path(__file__).resolve().parents[5]
REPO = PROJECT.parent
DATA_ROOT = PROJECT / "ml/initial_placement/data/transformer"
REFERENCE_ACTOR = PROJECT / "ml/layout_refinement/checkpoints/v004_reference.npz"
REFERENCE_MODEL = (
    PROJECT
    / "ml/layout_refinement/experiments/versions/v013_calibrated_quality/checkpoints/references_20261123.npz"
)

DEFAULT_PERTURB_STEPS = (1, 2, 4, 8)


@dataclass
class ReferenceCase:
    """One training or internal-validation instance with a perturbed start."""

    group: str
    blocks: int
    problem: ProblemInput
    initial: InitialPlacement
    reference_layout: np.ndarray
    target_metrics: np.ndarray
    perturbations: int
    perturb_steps: int
    split: str
    cache: dict = field(default_factory=dict)

    def __post_init__(self):
        self.reference_layout.setflags(write=False)
        self.target_metrics.setflags(write=False)


class ReferenceGraphCases:
    """Deterministically sample training/internal-validation target layouts."""

    def __init__(
        self,
        root=DATA_ROOT,
        split="training",
        *,
        per_scale=None,
        scales=None,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=20261125,
    ):
        if split not in ("training", "validation"):
            raise ValueError("split must be training or validation")
        steps = tuple(sorted({int(value) for value in perturb_steps}))
        if not steps or any(value < 1 for value in steps):
            raise ValueError("perturb_steps must contain positive integers")
        self.root = Path(root)
        self.split = split
        self.perturb_steps = steps
        self.data = LayoutDataset(self.root, split, preload=False)
        self.source = dict(
            version="floorset_lite_reference_perturbed",
            split=split,
            perturb_steps=steps,
            split_audit_sha256=self.data.split_audit_sha256,
            dataset_manifest_sha256=sha256(self.root / "manifest.json"),
            groupflow_used=False,
        )
        rng = np.random.default_rng(sample_seed)
        by_scale = {}
        requested_scales = None if scales is None else {int(value) for value in scales}
        for shard_id, layout_index in self.data.indices:
            record = self.data.records[shard_id]
            blocks = int(record["blocks"])
            if requested_scales is not None and blocks not in requested_scales:
                continue
            by_scale.setdefault(blocks, []).append((shard_id, layout_index))
        selected = []
        for blocks in sorted(by_scale):
            entries = by_scale[blocks]
            if per_scale is not None:
                count = min(len(entries), int(per_scale))
                order = rng.permutation(len(entries))[:count]
                entries = [entries[int(index)] for index in order]
            selected.extend(entries)
        if not selected:
            raise ValueError("no reference cases selected")
        order = rng.permutation(len(selected))
        self.indices = [selected[int(index)] for index in order]
        self.blocks = tuple(sorted(by_scale))
        self._step_order = np.asarray(self.perturb_steps)

    def __len__(self):
        return len(self.indices)

    def case_at(self, position, rng, *, perturb_steps=None):
        """Materialize one case, retrying on rejected ECBL perturbations."""
        shard_id, layout_index = self.indices[int(position) % len(self.indices)]
        record = self.data.records[shard_id]
        shard = self.data.shards[shard_id]
        block = shard[0][layout_index]
        present = block[:, 0] > 0
        areas = block[present, 0]
        flags = block[present, 1:]
        reference_tensor = shard[5][layout_index][present][:, [2, 3, 0, 1]].float()
        reference = reference_tensor.numpy().copy()
        known = allowed_geometry(reference_tensor, flags)
        inputs = (
            len(areas),
            areas,
            shard[1][layout_index],
            shard[2][layout_index],
            shard[3][layout_index],
            flags,
            known,
        )
        problem = ProblemInput.from_solve(*inputs)
        steps = int(rng.choice(self._step_order)) if perturb_steps is None else int(perturb_steps)
        if steps < 1:
            raise ValueError("perturb_steps must be positive")
        try:
            initial = perturb_reference(
                problem,
            reference_tensor,
                rng,
                steps=steps,
                extend_factor=2.0,
            )
        except RejectedCase as exc:
            raise RejectedCase(f"{exc}:{record['sha256'][:12]}:{layout_index}") from exc
        metrics = shard[6][layout_index].reshape(-1).numpy().copy()
        return ReferenceCase(
            group=f"{record['sha256'][:16]}:{layout_index}",
            blocks=int(problem.block_count),
            problem=problem,
            initial=initial,
            reference_layout=reference,
            target_metrics=metrics,
            perturbations=int(initial.producer.get("perturbations", 0)),
            perturb_steps=steps,
            split=self.split,
        )

    def sample(self, rng, *, avoid=None, attempts_per_position=4):
        """Sample a materializable case, avoiding an optional group set."""
        avoid = set() if avoid is None else set(avoid)
        candidates = [i for i, (shard, index) in enumerate(self.indices)
                      if f"{self.data.records[shard]['sha256'][:16]}:{index}" not in avoid]
        if not candidates:
            raise ValueError("no unused reference case remains")
        failures = {}
        for _ in range(max(1, attempts_per_position) * len(candidates)):
            position = int(candidates[int(rng.integers(len(candidates)))])
            try:
                case = self.case_at(position, rng)
            except RejectedCase as exc:
                key = str(exc).split(":", 1)[0]
                failures[key] = failures.get(key, 0) + 1
                continue
            return case, failures
        raise RejectedCase(f"unable to materialize a reference case: {failures}")
