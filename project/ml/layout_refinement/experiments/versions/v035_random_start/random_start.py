"""Randomized legal ECBL walks for controlled search-start experiments."""

import numpy as np

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import (
    ECBL,
    Decoder,
    Incompatible,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import (
    InitialPlacement,
)
from project.ml.layout_refinement.experiments.versions.v002_fixed_rooms.checks import (
    check_layout,
)


def random_legal_walk(problem, initial, *, steps=64, extend_factor=2., seed=0):
    """Take a goal-free random walk through hard-legal ECBL topologies."""
    rng = np.random.default_rng(seed)
    layout = np.asarray(initial.layout, dtype=float)
    sizes = layout[:, 2:].copy()
    rigid = problem.constraints[:, :2].any(axis=1)
    sizes[rigid] = problem.target_positions[rigid, 2:]
    topology = initial.topology
    if topology is None:
        topology = ECBL.from_layout(layout, extend_factor)
    visited = {topology}
    accepted = 0
    for _ in range(steps):
        actions = topology.edits(problem)
        moved = False
        for index in rng.permutation(len(actions)):
            candidate = topology.edited(actions[int(index)])
            if candidate in visited:
                continue
            try:
                _, decoded = Decoder(candidate, problem).decode(
                    sizes,
                    layout[:, :2],
                )
            except (Incompatible, ValueError):
                continue
            if not check_layout(problem, decoded).is_feasible:
                continue
            topology, layout = candidate, decoded
            visited.add(candidate)
            accepted += 1
            moved = True
            break
        if not moved:
            break
    return InitialPlacement(
        np.asarray(layout, dtype=float),
        dict(
            version="random_legal_ecbl_walk",
            source=initial.producer,
            requested_steps=int(steps),
            accepted_steps=int(accepted),
            seed=int(seed),
        ),
        topology=topology,
    ), accepted
