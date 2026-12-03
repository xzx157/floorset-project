"""Normalize zero-dropout attribute types, with no numeric change."""
import torch

def compile_model(model):
    for layer in model.modules():
        if isinstance(layer,torch.nn.MultiheadAttention):
            layer.dropout=float(layer.dropout)
        if isinstance(layer,torch.nn.Dropout):
            layer.p=float(layer.p)
    return torch.jit.freeze(torch.jit.script(model))
