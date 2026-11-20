"""Graph network from encoded floorplan constraints to normalized centers."""

import torch
from torch import nn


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
