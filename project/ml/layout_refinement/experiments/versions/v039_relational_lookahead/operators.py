"""Legacy ECBL edits plus global swap and relocate proposals."""

from dataclasses import dataclass

from ..v003_topology_ppo.ecbl import ECBL


ACTION_KINDS = ("swap", "swap_fb", "turn", "grow", "shrink", "relocate")


@dataclass(frozen=True)
class Relocate:
    """Move one corner-list insertion record to a different position."""

    source: int
    destination: int


def apply_action(topology, action):
    """Return the topology produced by a legacy or global action."""
    if not isinstance(topology, ECBL):
        raise ValueError("expected an ECBL topology")
    if not isinstance(action, tuple) or len(action) != 3:
        raise ValueError("an ECBL action must be a three-item tuple")
    kind, source, destination = action
    if kind not in ACTION_KINDS:
        raise ValueError(f"unknown ECBL action: {kind}")
    if kind != "relocate":
        return topology.edited(action)
    if (
        isinstance(source, bool)
        or isinstance(destination, bool)
        or not isinstance(source, int)
        or not isinstance(destination, int)
        or not 0 <= source < len(topology.order)
        or not 0 <= destination < len(topology.order)
        or source == destination
    ):
        raise ValueError("relocate indices must be distinct valid insertion positions")
    order = list(topology.order)
    direction = list(topology.direction)
    cover = list(topology.cover)
    record = (order.pop(source), direction.pop(source), cover.pop(source))
    order.insert(destination, record[0])
    direction.insert(destination, record[1])
    cover.insert(destination, record[2])
    # The first insertion is always the root and has no wall orientation/cover.
    direction[0] = 0
    cover[0] = 0
    return ECBL(tuple(order), tuple(direction), tuple(cover), topology.block_count)


def action_blocks(topology, action):
    """Return the two block/room ids touched by an action."""
    _, source, destination = action
    return int(topology.order[source]), int(topology.order[destination])
