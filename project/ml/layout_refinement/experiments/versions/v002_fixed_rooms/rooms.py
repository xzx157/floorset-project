"""Immutable output of a room decoder, with explicit block-to-room ownership."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json

import numpy as np

from ..v001_lp_geometry.contracts import array_copy, matrix


ROOM_TOLERANCE = 1e-7


@dataclass(frozen=True)
class FixedRooms:
    rooms: np.ndarray
    block_to_room: np.ndarray
    block_sizes: np.ndarray
    frame: np.ndarray | None = None
    encoding: str = "fixed_rooms/v1"
    fingerprint: str = field(init=False)

    def __post_init__(self):
        if self.encoding != "fixed_rooms/v1":
            raise ValueError("Expected fixed_rooms/v1 decoded geometry")
        rooms = matrix(self.rooms, 4, "rooms")
        sizes = matrix(self.block_sizes, 2, "block_sizes")
        owners = array_copy(self.block_to_room)
        if owners.shape != (len(sizes),) or not np.isfinite(owners).all():
            raise ValueError("block_to_room must have one room ID per block")
        if ((owners != np.floor(owners)) | (owners < 0) | (owners >= len(rooms))).any():
            raise ValueError("Invalid block_to_room ID")
        owners = owners.astype(np.int64)
        if len(set(owners.tolist())) != len(owners):
            raise ValueError("A room can contain at most one block")
        if (sizes <= 0).any() or (rooms[:, :2] < 0).any() or (rooms[:, 2:] < 0).any():
            raise ValueError("Block sizes must be positive and room geometry nonnegative")
        if self.frame is None:
            if len(rooms):
                low = rooms[:, :2].min(axis=0)
                high = (rooms[:, :2] + rooms[:, 2:]).max(axis=0)
                frame = np.r_[low, high - low]
            else:
                frame = np.zeros(4)
        else:
            frame = array_copy(self.frame)
        if frame.shape != (4,) or not np.isfinite(frame).all() or (frame < 0).any():
            raise ValueError("frame must be finite nonnegative (x,y,w,h)")
        if len(rooms):
            if (frame[2:] <= 0).any():
                raise ValueError("A nonempty room partition needs a positive frame")
            if ((rooms[:, :2] < frame[:2] - 1e-9).any()
                    or (rooms[:, :2] + rooms[:, 2:] > frame[:2] + frame[2:] + 1e-9).any()):
                raise ValueError("Room outside the fixed frame")
            overlap = np.minimum(rooms[:, None, :2] + rooms[:, None, 2:],
                                 rooms[None, :, :2] + rooms[None, :, 2:])
            overlap -= np.maximum(rooms[:, None, :2], rooms[None, :, :2])
            if np.triu((overlap > 1e-9).all(axis=2), 1).any():
                raise ValueError("Decoded rooms overlap")
            room_area = rooms[:, 2:].prod(axis=1).sum()
            frame_area = frame[2:].prod()
            if not np.isfinite(frame_area) or not np.isclose(room_area, frame_area, rtol=1e-9, atol=1e-9):
                raise ValueError("Rooms must tile the fixed frame; include empty rooms explicitly")
        elif len(sizes) or frame[2:].any():
            raise ValueError("An empty partition must have no blocks and zero frame dimensions")
        for name, value in (("rooms", rooms), ("block_to_room", owners),
                            ("block_sizes", sizes), ("frame", frame)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        raw = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        object.__setattr__(self, "fingerprint", hashlib.sha256(raw.encode()).hexdigest())

    def as_dict(self):
        return {"encoding": self.encoding, "rooms": self.rooms.tolist(),
                "block_to_room": self.block_to_room.tolist(),
                "block_sizes": self.block_sizes.tolist(), "frame": self.frame.tolist()}

    def block_bounds(self):
        assigned = self.rooms[self.block_to_room]
        return assigned[:, :2].copy(), assigned[:, :2] + assigned[:, 2:] - self.block_sizes


def as_fixed_rooms(value):
    if isinstance(value, FixedRooms):
        return value
    if not isinstance(value, Mapping) or value.get("encoding") != "fixed_rooms/v1":
        raise ValueError("Decoded fixed_rooms/v1 is required; a separation DAG does not define rooms")
    expected = {"encoding", "rooms", "block_to_room", "block_sizes", "frame"}
    if set(value) - expected or not expected.difference({"frame"}).issubset(value):
        raise ValueError("Invalid fixed_rooms/v1 fields")
    return FixedRooms(**value)
