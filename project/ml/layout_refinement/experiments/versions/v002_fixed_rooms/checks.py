"""Hard block checks plus exact supplied dimensions and fixed-room containment."""

from dataclasses import asdict, dataclass

import numpy as np

from ..v001_lp_geometry.checks import HardCheck as BaseHardCheck
from ..v001_lp_geometry.checks import check_layout as check_blocks
from ..v001_lp_geometry.contracts import array_copy
from .rooms import ROOM_TOLERANCE, as_fixed_rooms


@dataclass(frozen=True)
class RoomCheck(BaseHardCheck):
    room_violations: int = 0
    size_violations: int = 0


def check_layout(problem, layout, rooms=None):
    hard = check_blocks(problem, layout)
    values = asdict(hard)
    if rooms is None or not hard.is_feasible:
        return RoomCheck(**values)
    try:
        decoded = as_fixed_rooms(rooms)
    except (ValueError, TypeError) as exc:
        return RoomCheck(False, reason=str(exc))
    if len(decoded.block_sizes) != problem.block_count:
        return RoomCheck(False, reason="room_block_count_mismatch")
    r = array_copy(layout)
    low, high = decoded.block_bounds()
    outside = ((r[:, :2] < low - ROOM_TOLERANCE)
               | (r[:, :2] > high + ROOM_TOLERANCE)).any(axis=1)
    size_count = int((r[:, 2:] != decoded.block_sizes).any(axis=1).sum())
    room_count = int(outside.sum())
    values.update(is_feasible=not (size_count or room_count),
                  reason="fixed_room_violation" if size_count or room_count else "")
    return RoomCheck(**values, room_violations=room_count, size_violations=size_count)
