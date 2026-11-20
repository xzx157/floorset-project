"""Prepare the official constraints and encode graph inputs for the center model."""

import torch


def prepare_geometry(block_count, area_targets, constraints, target_positions):
    """Return CPU areas, constraint flags and the permitted known geometry."""
    areas = area_targets[:block_count].cpu()
    flags = constraints[:block_count].cpu()
    rigid = (flags[:, :2] > 0).any(dim=1)
    if target_positions is None and rigid.any():
        raise ValueError("Fixed or preplaced blocks require target_positions")
    known = (target_positions[:block_count].cpu() if target_positions is not None
             else areas.new_full((block_count, 4), -1))
    if (known[rigid, 2:] <= 0).any():
        raise ValueError("Missing required fixed or preplaced dimensions")
    return areas, flags, known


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
