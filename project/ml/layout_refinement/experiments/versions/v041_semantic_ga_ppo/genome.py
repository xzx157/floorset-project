"""Record-aware ECBL crossover preserving block/L/T coupling."""

import numpy as np

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import (
    ECBL,
)
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.genome import (
    Individual,
    decode_raw,
    evaluate_topology,
    mutate_topology,
)


def _records(topology):
    return [
        (int(block), int(direction), int(cover))
        for block, direction, cover in zip(
            topology.order,
            topology.direction,
            topology.cover,
        )
    ]


def _repair_records(records, n, order_hint):
    """Keep first real block occurrence and replace duplicates with missing ids."""
    repaired = [list(record) for record in records]
    seen, duplicates, missing = set(), [], set(range(n))
    for index, (block, _, _) in enumerate(repaired):
        if block >= n:
            continue
        if block in seen:
            duplicates.append(index)
        else:
            seen.add(block)
            missing.discard(block)
    hint = (
        [block for block in order_hint if block < n and block in missing]
        + [block for block in range(n) if block in missing]
    )
    if len(duplicates) != len(hint):
        return None
    for index, block in zip(duplicates, hint):
        repaired[index][0] = int(block)
    if repaired:
        repaired[0][1] = 0
        repaired[0][2] = 0
    false_id = n
    for record in repaired:
        if record[0] >= n:
            record[0] = false_id
            false_id += 1
    if sorted(record[0] for record in repaired if record[0] < n) != list(range(n)):
        return None
    return repaired


def semantic_crossover_topologies(
    problem,
    objective,
    first,
    second,
    sizes,
    reference_xy,
    rng,
    *,
    attempts=12,
):
    """Cross full ECBL records, then repair the real-block permutation."""
    n = int(problem.block_count)
    first_records = _records(first)
    second_records = _records(second)
    if len(first_records) < 2 or len(second_records) < 2:
        return None
    upper = min(len(first_records), len(second_records)) - 1
    cuts = np.unique(
        np.asarray(
            [1 + int(rng.integers(max(1, upper))) for _ in range(attempts)]
            + [max(1, upper // 2)],
            dtype=int,
        )
    )
    children = []
    hint = [block for block, _, _ in second_records]
    for cut in cuts:
        if cut < 1 or cut > upper:
            continue
        records = first_records[:cut] + second_records[cut:]
        repaired = _repair_records(records, n, hint)
        if repaired is None:
            continue
        try:
            child = ECBL(
                tuple(record[0] for record in repaired),
                tuple(record[1] for record in repaired),
                tuple(record[2] for record in repaired),
                n,
            )
        except (TypeError, ValueError):
            continue
        raw = decode_raw(problem, child, sizes, reference_xy)
        if raw is None:
            continue
        cost = float(objective.measure(raw)[0])
        children.append((cost, child))
    if not children:
        return None
    cost, child = min(children, key=lambda item: item[0])
    return child, cost
