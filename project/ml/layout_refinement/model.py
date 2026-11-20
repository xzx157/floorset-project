"""Score proposed moves in an existing legal floorplan."""

from torch import nn

FEATURE_NAMES = (
    "is_block_push",
    "is_component_push",
    "is_group_attach",
    "dx_over_scale",
    "dy_over_scale",
    "moved_block_fraction",
    "moved_area_fraction",
    "incident_weight_fraction",
    "touches_outer_edge",
)


class MoveScorer(nn.Module):
    """Predict the candidate's cost reduction from cheap geometric features."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(len(FEATURE_NAMES), 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features):
        return self.layers(features).squeeze(-1)
