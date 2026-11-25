"""Fixed-action value network shared by fitted Q and the one-step control."""

import numpy as np
import torch
from torch import nn

from .search import FEATURE_NAMES, OPERATORS


class OperatorPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        features = len(FEATURE_NAMES)
        self.register_buffer("mean", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.net = nn.Sequential(
            nn.Linear(features, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, len(OPERATORS)),
        )

    def forward(self, features):
        return self.net(((features - self.mean) / self.scale).clamp(-8., 8.))

    @torch.inference_mode()
    def choose(self, features, mask):
        values = self(torch.as_tensor(features)).numpy()
        return int(np.argmax(np.where(mask, values, -np.inf)))

    def save(self, path, training):
        with path.open("xb") as stream:
            torch.save(dict(features=FEATURE_NAMES, actions=OPERATORS, weights=self.state_dict(),
                            training=training), stream)

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["features"] != FEATURE_NAMES or checkpoint["actions"] != OPERATORS:
            raise ValueError("incompatible operator checkpoint")
        model = cls()
        model.load_state_dict(checkpoint["weights"])
        return model.eval()
