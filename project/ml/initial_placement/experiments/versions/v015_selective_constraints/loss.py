"""Supervision, contest-quality proxies and unrolled displacement penalties."""

import torch
from torch.nn import functional as F

from .output import decode


def pair_geometry(rectangles):
    lo, hi = rectangles[..., :2], rectangles[..., :2] + rectangles[..., 2:]
    overlap = torch.minimum(hi[:, :, None], hi[:, None, :]) - torch.maximum(lo[:, :, None], lo[:, None, :])
    gaps = torch.stack((lo[:, None, :, 0] - hi[:, :, None, 0], lo[:, :, None, 0] - hi[:, None, :, 0],
                        lo[:, None, :, 1] - hi[:, :, None, 1], lo[:, :, None, 1] - hi[:, None, :, 1]), -1)
    return overlap, gaps


def mean_masked(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def relaxed_positions(rectangles, batch, rounds=4):
    """Differentiable parallel separating updates; final exact checking is separate."""
    current = rectangles
    valid = batch['valid']
    movable = valid & (batch['flags'][..., 1] == 0)
    pairs = valid[:, :, None] & valid[:, None, :] & ~torch.eye(valid.shape[1], device=valid.device, dtype=torch.bool)[None]
    for _ in range(rounds):
        overlap, gaps = pair_geometry(current)
        collision = pairs & (overlap > 0).all(-1)
        choice = gaps.argmax(-1)
        amount = (-gaps.max(-1).values).clamp_min(0) * collision
        unit = F.one_hot(choice, 4).to(current.dtype)
        movement = torch.stack((-unit[..., 0] + unit[..., 1], -unit[..., 2] + unit[..., 3]), -1)
        divisor = (movable[:, :, None].float() + movable[:, None, :].float()).clamp_min(1)
        shifts = (movement * (amount / divisor)[..., None]).sum(2)
        shifts = shifts / collision.sum(-1).clamp_min(1)[..., None]
        xy = current[..., :2] + shifts * movable[..., None]
        current = torch.cat((xy, current[..., 2:]), -1)
    return current


def objective(prediction, batch, geometry_weight):
    rectangles = decode(prediction, batch)
    target, valid = batch['target'], batch['valid']
    movable = valid & (batch['flags'][..., 1] == 0)
    free_shape = valid & (batch['prescribed'] <= 0).any(-1)
    centers = rectangles[..., :2] + rectangles[..., 2:] / 2
    target_centers = target[..., :2] + target[..., 2:] / 2
    center_loss = mean_masked(F.smooth_l1_loss(centers, target_centers, reduction='none').sum(-1), movable)
    ratio = torch.log(rectangles[..., 2].clamp_min(1e-8) / rectangles[..., 3].clamp_min(1e-8))
    target_ratio = torch.log(target[..., 2].clamp_min(1e-8) / target[..., 3].clamp_min(1e-8))
    shape_loss = mean_masked(F.smooth_l1_loss(ratio, target_ratio, reduction='none'), free_shape)
    n = valid.shape[1]
    pairs = valid[:, :, None] & valid[:, None, :] & torch.ones(n, n, device=valid.device, dtype=torch.bool).triu(1)[None]
    overlap, gaps = pair_geometry(rectangles)
    target_overlap, target_gaps = pair_geometry(target)
    labels = target_gaps.argmax(-1)
    direction_loss = F.cross_entropy(prediction['directions'][pairs], labels[pairs])
    same_group = (batch['flags'][:, :, None, 3] == batch['flags'][:, None, :, 3]) & (batch['flags'][:, :, None, 3] > 0)
    group_pairs = pairs & same_group
    touching = (target_gaps.abs().min(-1).values < 1e-5) & (target_overlap.max(-1).values > 1e-5)
    contact_values = F.binary_cross_entropy_with_logits(prediction['contacts'], touching.float(), reduction='none',
                                                       pos_weight=rectangles.new_tensor(5.0))
    contact_loss = mean_masked(contact_values, group_pairs)
    overlap_loss = mean_masked(overlap.clamp_min(0).prod(-1), pairs) * n
    contact_gap = gaps.gather(-1, labels[..., None]).squeeze(-1).abs()
    contact_penalty = mean_masked(contact_gap, group_pairs & touching)
    low = rectangles[..., :2].masked_fill(~valid[..., None], float('inf')).amin(1)
    high = (rectangles[..., :2] + rectangles[..., 2:]).masked_fill(~valid[..., None], float('-inf')).amax(1)
    target_low = target[..., :2].masked_fill(~valid[..., None], float('inf')).amin(1)
    target_high = (target[..., :2] + target[..., 2:]).masked_fill(~valid[..., None], float('-inf')).amax(1)
    distances = torch.stack((rectangles[..., 0] - low[:, None, 0], high[:, None, 0] - rectangles[..., 0] - rectangles[..., 2],
                             high[:, None, 1] - rectangles[..., 1] - rectangles[..., 3], rectangles[..., 1] - low[:, None, 1]), -1)
    boundary = (batch['flags'][..., 4:5].long() & torch.tensor([1, 2, 4, 8], device=valid.device)) != 0
    boundary_loss = mean_masked(distances.square(), boundary & valid[..., None])
    bbox = ((high - low).prod(-1) / (target_high - target_low).prod(-1).clamp_min(1e-6) - 1).clamp_min(0).mean()

    def wire(c):
        block = ((c[:, :, None] - c[:, None, :]).abs().sum(-1) * batch['block_weights']).sum((1, 2)) / 2
        pin = ((c[:, :, None] - batch['pins'][:, None]).abs().sum(-1) * batch['pin_weights']).sum((1, 2))
        return block + pin

    wire_loss = (wire(centers) / wire(target_centers).clamp_min(1e-6) - 1).clamp_min(0).mean()
    relaxed = relaxed_positions(rectangles, batch)
    movement = mean_masked((rectangles[..., :2] - relaxed[..., :2].detach()).square().sum(-1), movable)
    supervision = center_loss + 0.1 * shape_loss + 0.05 * direction_loss + 0.02 * contact_loss
    geometry = 0.15 * wire_loss + 0.1 * bbox + 3 * overlap_loss + boundary_loss + 0.5 * contact_penalty + 2 * movement
    total = supervision + geometry_weight * geometry
    metrics = dict(loss=total, center=center_loss, shape=shape_loss, direction=direction_loss,
                   contact=contact_loss, overlap=overlap_loss, boundary=boundary_loss,
                   group_contact=contact_penalty, wire=wire_loss, bbox=bbox, movement=movement)
    return total, {key: float(value.detach()) for key, value in metrics.items()}
