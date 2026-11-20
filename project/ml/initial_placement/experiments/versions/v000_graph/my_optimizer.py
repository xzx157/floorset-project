"""CPU graph regressor with a deterministic rectangle placer."""

import math
from pathlib import Path

import torch
from torch import nn

from iccad2026_evaluate import FloorplanOptimizer

CHECKPOINT = Path(__file__).resolve().parent / "checkpoints/model.pt"


def graph_inputs(areas, b2b, p2b, pins, constraints, known):
    """Encode only the fields available at solve time."""
    n = len(areas)
    scale = areas.sum().sqrt()
    fixed = constraints[:, 0] > 0
    anchored = constraints[:, 1] > 0
    rigid = fixed | anchored
    boundary = constraints[:, 4].long()
    boundary_bits = (boundary[:, None] & torch.tensor([1, 2, 4, 8])) != 0
    known_mask = torch.stack((anchored, anchored, rigid, rigid), dim=1)
    geometry = torch.where(known_mask, known / scale, 0.0)

    edges = b2b[(b2b[:, :2] >= 0).all(dim=1) & (b2b[:, :2] < n).all(dim=1)]
    src, dst = edges[:, 0].long(), edges[:, 1].long()
    weight = edges[:, 2].clamp_min(0)
    adjacency = areas.new_zeros((n, n))
    adjacency.index_put_((src, dst), weight, accumulate=True)
    adjacency.index_put_((dst, src), weight, accumulate=True)
    degree = adjacency.sum(dim=1, keepdim=True)
    adjacency = adjacency / degree.clamp_min(1e-12)

    edges = p2b[(p2b[:, 0] >= 0) & (p2b[:, 0] < len(pins))
                & (p2b[:, 1] >= 0) & (p2b[:, 1] < n)]
    pin_idx, block_idx = edges[:, 0].long(), edges[:, 1].long()
    weight = edges[:, 2:3].clamp_min(0)
    pin_weight = areas.new_zeros((n, 1)).index_add_(0, block_idx, weight)
    pin_centroid = areas.new_zeros((n, 2)).index_add_(
        0, block_idx, pins[pin_idx] * weight / scale)
    pin_centroid = pin_centroid / pin_weight.clamp_min(1e-12)
    features = torch.cat((
        (areas.sqrt() / scale)[:, None], fixed[:, None], anchored[:, None],
        boundary_bits, geometry, pin_centroid, pin_weight > 0,
        degree / degree.sum().clamp_min(1e-12),
    ), dim=1)
    return features, adjacency, scale


class CenterModel(nn.Module):
    """Two rounds of weighted neighbor aggregation and a center head."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(15, 32)
        self.message_layers = nn.ModuleList(nn.Linear(64, 32) for _ in range(2))
        self.center = nn.Linear(32, 2)

    def forward(self, features, adjacency):
        state = self.encode(features).relu()
        for layer in self.message_layers:
            state = state + layer(torch.cat((state, adjacency @ state), dim=1)).relu()
        return self.center(state)


def closest_origin(preferred_x, preferred_y, width, height, obstacles):
    """Choose a nearby nonoverlapping origin from eight candidate rows."""
    rows = {preferred_y, 0.0}
    for _, y, _, h in obstacles:
        rows.add(y + h)
        if y >= height:
            rows.add(y - height)

    best = (math.inf, 0.0, 0.0)
    for y in sorted(rows, key=lambda row: (abs(row - preferred_y), row))[:8]:
        blocked = sorted((ox, ox + ow) for ox, oy, ow, oh in obstacles
                         if y < oy + oh and oy < y + height)
        cursor = 0.0
        origins = []
        for left, right in blocked:
            if left - cursor >= width:
                origins.append(max(cursor, min(preferred_x, left - width)))
            cursor = max(cursor, right)
        # No fixed outline. The interval to the right is always available.
        origins.append(max(cursor, preferred_x))
        x = min(origins, key=lambda value: (abs(value - preferred_x), value))
        best = min(best, (math.hypot(x - preferred_x, y - preferred_y), y, x))
    return best[2], best[1]


def place_rectangles(centers, areas, constraints, known):
    area_values, flags, geometry = areas.tolist(), constraints.tolist(), known.tolist()
    positions = {i: tuple(geometry[i]) for i, flag in enumerate(flags) if flag[1] > 0}
    movable = sorted(set(range(len(areas))) - positions.keys(),
                     key=lambda i: (-area_values[i], i))
    for i in movable:
        if flags[i][0] > 0:
            w, h = geometry[i][2:]
        else:
            w = h = math.sqrt(area_values[i])
        cx, cy = centers[i]
        x, y = closest_origin(max(0.0, cx - w / 2), max(0.0, cy - h / 2),
                              w, h, positions.values())
        positions[i] = (x, y, w, h)
    return [positions[i] for i in range(len(areas))]


class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        self.model = CenterModel()
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.inference_mode()
    def solve(self, block_count, area_targets, b2b_connectivity,
              p2b_connectivity, pins_pos, constraints, target_positions=None):
        areas = area_targets[:block_count].cpu()
        flags = constraints[:block_count].cpu()
        if block_count == 0:
            return []
        rigid = (flags[:, :2] > 0).any(dim=1)
        if target_positions is None and rigid.any():
            raise ValueError("Fixed or preplaced blocks require target_positions")
        known = (target_positions[:block_count].cpu() if target_positions is not None
                 else areas.new_full((block_count, 4), -1))
        if (known[rigid, 2:] <= 0).any():
            raise ValueError("Missing required fixed or preplaced dimensions")
        features, adjacency, scale = graph_inputs(
            areas, b2b_connectivity.cpu(), p2b_connectivity.cpu(), pins_pos.cpu(),
            flags, known)
        centers = self.model(features, adjacency) * scale
        if not torch.isfinite(centers).all():
            raise ValueError("Model predicted a non-finite center")
        if self.verbose:
            print(f"CPU model predicted {block_count} block centers")
        return place_rectangles(centers.tolist(), areas, flags, known)
