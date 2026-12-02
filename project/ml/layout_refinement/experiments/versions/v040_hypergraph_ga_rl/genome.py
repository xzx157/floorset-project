"""ECBL genomes with structured crossover, global mutation and aging."""

from dataclasses import dataclass

import numpy as np

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import (
    Decoder,
    ECBL,
    Incompatible,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.operators import (
    apply_action,
)


@dataclass
class Individual:
    topology: ECBL
    raw_cost: float
    age: int = 0
    lineage: str = "initial"
    evaluated: int = 0

    def clone(self, **changes):
        values = dict(
            topology=self.topology,
            raw_cost=self.raw_cost,
            age=self.age,
            lineage=self.lineage,
            evaluated=self.evaluated,
        )
        values.update(changes)
        return Individual(**values)


def decode_raw(problem, topology, sizes, reference_xy):
    try:
        _, raw = Decoder(topology, problem).decode(sizes, reference_xy)
    except (Incompatible, ValueError):
        return None
    return raw


def evaluate_topology(problem, objective, topology, sizes, reference_xy):
    raw = decode_raw(problem, topology, sizes, reference_xy)
    if raw is None:
        return None
    return float(objective.measure(raw)[0])


def _mutation_actions(problem, topology, rng, limit=96):
    actions = list(topology.edits(problem))
    active = topology.active_count
    n = int(problem.block_count)
    flags = problem.constraints
    movable = [
        index
        for index, block in enumerate(topology.order[:active])
        if block < n and not flags[int(block), 1]
    ]
    if len(movable) >= 2:
        for _ in range(max(4, min(24, len(movable)))):
            left, right = sorted(
                int(value)
                for value in rng.choice(movable, size=2, replace=False)
            )
            if right - left > 1:
                actions.append(("swap", left, right))
        for _ in range(max(2, len(movable) // 3)):
            source = int(rng.choice(movable))
            destination = int(rng.integers(len(topology.order)))
            if source != destination:
                actions.append(("relocate", source, destination))
    rng.shuffle(actions)
    return actions[:limit]


def mutate_topology(
    problem,
    objective,
    topology,
    sizes,
    reference_xy,
    rng,
    *,
    steps=1,
    greedy_probability=.35,
):
    current, current_cost = topology, None
    for _ in range(max(1, int(steps))):
        proposals = []
        for action in _mutation_actions(problem, current, rng):
            try:
                proposal = apply_action(current, action)
            except ValueError:
                continue
            raw = decode_raw(problem, proposal, sizes, reference_xy)
            if raw is None:
                continue
            cost = float(objective.measure(raw)[0])
            proposals.append((cost, proposal, raw))
            if len(proposals) >= 12:
                break
        if not proposals:
            return None
        if rng.random() < greedy_probability:
            current_cost, current, _ = min(proposals, key=lambda item: item[0])
        else:
            current_cost, current, _ = proposals[int(rng.integers(len(proposals)))]
    if current_cost is None:
        current_cost = evaluate_topology(
            problem,
            objective,
            current,
            sizes,
            reference_xy,
        )
    if current_cost is None:
        return None
    return current, float(current_cost)


def crossover_topologies(
    problem,
    objective,
    first,
    second,
    sizes,
    reference_xy,
    rng,
):
    """Recombine real insertion order while retaining one parent's L/T."""
    n = int(problem.block_count)
    first_real = [block for block in first.order if block < n]
    second_real = [block for block in second.order if block < n]
    if len(first_real) != n or len(second_real) != n:
        return None
    cut = int(rng.integers(1, max(2, len(first.order))))
    prefix = [block for block in first.order[:cut] if block < n]
    used = set(prefix)
    fill = [block for block in second_real if block not in used]
    order = list(first.order)
    replacement = iter(fill)
    for index, token in enumerate(order):
        if index >= cut and token < n:
            try:
                order[index] = next(replacement)
            except StopIteration:
                return None
    if sorted(block for block in order if block < n) != list(range(n)):
        return None
    child = ECBL(
        tuple(order),
        tuple(first.direction),
        tuple(first.cover),
        n,
    )
    raw = decode_raw(problem, child, sizes, reference_xy)
    if raw is None:
        return None
    return child, float(objective.measure(raw)[0])
