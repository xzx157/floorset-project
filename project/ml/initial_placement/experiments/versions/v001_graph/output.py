"""Decode normalized network predictions into official floorplan output."""

import torch

from .legalize import place_rectangles


def decode_placement(normalized_centers, scale, areas, flags, known):
    """Return (x, y, w, h) rectangles in the original block order."""
    centers = normalized_centers * scale
    if not torch.isfinite(centers).all():
        raise ValueError("Model predicted a non-finite center")
    return place_rectangles(centers.tolist(), areas, flags, known)
