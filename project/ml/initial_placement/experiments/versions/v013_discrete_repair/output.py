"""Differentiable area/shape decoding and immutable geometry."""

import torch


def decode(prediction, batch):
    ratio = prediction['log_ratios'].gather(1, batch['shape_source']).clamp(-8, 8)
    side = batch['shape_area'].clamp_min(1e-12).sqrt()
    dimensions = torch.stack((side * (ratio / 2).exp(), side * (-ratio / 2).exp()), -1)
    specified = (batch['prescribed'] > 0).all(-1)
    dimensions = torch.where(specified[..., None], batch['prescribed'], dimensions)
    anchored = batch['flags'][..., 1] > 0
    centers = torch.where(anchored[..., None], batch['known'][..., :2] + dimensions / 2, prediction['centers'])
    return torch.cat((centers - dimensions / 2, dimensions), -1)
