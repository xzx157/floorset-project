"""Training-split FloorSet references converted into legal perturbed ECBL starts."""

import numpy as np

from ..v001_lp_geometry.contracts import ProblemInput, array_copy
from ..v002_fixed_rooms.checks import check_layout
from ..v003_topology_ppo.ecbl import ECBL, Decoder, Incompatible
from ..v003_topology_ppo.search import InitialPlacement


class RejectedCase(ValueError):
    """A sampled layout could not supply a usable search start."""


def perturb_reference(problem, reference, rng, *, steps, extend_factor):
    reference = array_copy(reference)
    if not check_layout(problem, reference).is_feasible:
        raise RejectedCase("invalid_reference_layout")
    try:
        topology = ECBL.from_layout(reference, extend_factor)
    except Incompatible as exc:
        raise RejectedCase("incompatible_reference_ecbl") from exc
    sizes = reference[:, 2:].copy()
    rigid = problem.constraints[:, :2].any(axis=1)
    sizes[rigid] = problem.target_positions[rigid, 2:]
    layout = reference
    visited = {topology}
    for _ in range(steps):
        edits = topology.edits(problem)
        for index in rng.permutation(len(edits)):
            candidate = topology.edited(edits[index])
            if candidate in visited:
                continue
            try:
                rooms, decoded = Decoder(candidate, problem).fixed_rooms(sizes, layout[:, :2])
            except ValueError:
                continue
            if np.array_equal(decoded, layout) or np.array_equal(decoded, reference):
                continue
            if check_layout(problem, decoded, rooms).is_feasible:
                topology, layout = candidate, decoded
                visited.add(topology)
                break
        else:
            break
    perturbations = len(visited) - 1
    if perturbations == 0:
        raise RejectedCase("no_legal_reference_perturbation")
    return InitialPlacement(layout, dict(version="floorset_lite_reference", perturbations=perturbations),
                            topology=topology)


class ReferenceCases:
    def __init__(self, root, *, steps, extend_factor):
        import torch
        from project.ml.initial_placement.transformer_dataset import LayoutDataset, allowed_geometry

        torch.set_num_threads(2)
        self.data = LayoutDataset(root, "training")
        self.mask_geometry = allowed_geometry
        self.steps = steps
        self.extend_factor = extend_factor
        self.source = dict(version="floorset_lite_reference", split="training", perturb_steps=steps,
                           split_audit_sha256=self.data.split_audit_sha256)

    def next(self, rng):
        shard_id, index = self.data.indices[int(rng.integers(len(self.data)))]
        shard = self.data.shards[shard_id]
        block = shard[0][index]
        present = block[:, 0] > 0
        areas, flags = block[present, 0], block[present, 1:]
        reference = shard[5][index][present][:, [2, 3, 0, 1]]
        known = self.mask_geometry(reference, flags)
        problem = ProblemInput.from_solve(
            len(areas), areas, shard[1][index], shard[2][index], shard[3][index], flags, known,
        )
        initial = perturb_reference(problem, reference, rng, steps=self.steps, extend_factor=self.extend_factor)
        return problem, initial
