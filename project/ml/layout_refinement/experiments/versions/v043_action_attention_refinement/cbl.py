"""Per-block ECBL topology features for refinement-state embeddings."""

import numpy as np


CBL_FEATURES = (
    "order_fraction",
    "insertion_direction",
    "cover_fraction",
    "wall_west",
    "wall_south",
    "wall_east",
    "wall_north",
    "shared_wall_count",
    "active_room_fraction",
    "false_room_fraction",
)

CBL_ACTION_FEATURES = (
    "source_real_room",
    "source_active_room",
    "source_token_fraction",
    "source_position_fraction",
    "source_insertion_direction",
    "source_cover_fraction",
    "source_wall_degree_fraction",
    "destination_real_room",
    "destination_active_room",
    "destination_token_fraction",
    "destination_position_fraction",
    "destination_insertion_direction",
    "destination_cover_fraction",
    "destination_wall_degree_fraction",
    "same_room",
)


def cbl_node_features(topology, problem):
    n = int(problem.block_count)
    rows = np.zeros((n, len(CBL_FEATURES)), dtype=np.float32)
    if n == 0:
        return rows
    bounds = topology.walls()
    active_positions = {
        int(block): position
        for position, block in enumerate(topology.order[: topology.active_count])
        if int(block) < n
    }
    wall_limit = max(1., float(bounds.max(initial=1)))
    for block in range(n):
        position = active_positions.get(block)
        if position is None:
            continue
        room_bounds = bounds[block]
        shared = 0
        for other, other_bounds in enumerate(bounds):
            if other == block:
                continue
            if (
                room_bounds[0] == other_bounds[2]
                or room_bounds[2] == other_bounds[0]
                or room_bounds[1] == other_bounds[3]
                or room_bounds[3] == other_bounds[1]
            ):
                shared += 1
        rows[block] = (
            position / max(1, len(topology.order) - 1),
            float(topology.direction[position]),
            topology.cover[position] / max(1, topology.active_count),
            room_bounds[0] / wall_limit,
            room_bounds[1] / wall_limit,
            room_bounds[2] / wall_limit,
            room_bounds[3] / wall_limit,
            shared / max(1, len(bounds) - 1),
            topology.active_count / max(1, n),
            sum(block_id >= n for block_id in topology.order)
            / max(1, len(topology.order)),
        )
    return rows


def cbl_action_features(topology, problem, block_a, block_b):
    """Describe the two CBL records touched by every candidate action."""
    n = int(problem.block_count)
    active = topology.active_count
    bounds = topology.walls()
    positions = {
        int(block): position
        for position, block in enumerate(topology.order[:active])
    }
    token_limit = max(1, len(topology.order) - 1)
    degree = np.zeros(len(bounds), dtype=np.float32)
    for room, room_bounds in enumerate(bounds):
        degree[room] = sum(
            room_bounds[0] == other[2]
            or room_bounds[2] == other[0]
            or room_bounds[1] == other[3]
            or room_bounds[3] == other[1]
            for other_room, other in enumerate(bounds)
            if other_room != room
        )

    def endpoint(room):
        room = int(room)
        position = positions.get(room)
        row = np.zeros(7, dtype=np.float32)
        row[0] = float(room < n)
        row[1] = float(position is not None)
        row[2] = room / token_limit
        if position is None:
            return row
        room_bounds = bounds[room]
        row[3] = position / token_limit
        row[4] = float(topology.direction[position])
        row[5] = topology.cover[position] / max(1, active)
        row[6] = degree[room] / max(1, len(bounds) - 1)
        return row

    first = np.asarray(
        [endpoint(room) for room in np.atleast_1d(block_a)],
        dtype=np.float32,
    )
    second = np.asarray(
        [endpoint(room) for room in np.atleast_1d(block_b)],
        dtype=np.float32,
    )
    same = np.asarray(
        np.atleast_1d(block_a) == np.atleast_1d(block_b),
        dtype=np.float32,
    )[:, None]
    result = np.c_[first, second, same]
    if result.shape != (len(first), len(CBL_ACTION_FEATURES)):
        raise ValueError("unexpected CBL action feature width")
    if not np.isfinite(result).all():
        raise ValueError("non-finite CBL action feature")
    return result
