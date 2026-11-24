"""Attach v3 features to every generated node for cross-menu scoring."""

import numpy as np

from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    StructuralEnvironment,
)


class CrossMenuEnvironment(StructuralEnvironment):
    def __init__(self, *args, feature_period=8, **kwargs):
        super().__init__(*args, **kwargs)
        if feature_period < 1:
            raise ValueError("feature_period must be positive")
        self.feature_period = int(feature_period)

    def candidates(self, *args, **kwargs):
        nodes, actions = super().candidates(*args, **kwargs)
        if not nodes:
            return nodes, actions
        parent = args[0]
        features = self.move_features(parent, nodes, actions, self.feature_period)
        for node, row in zip(nodes, features):
            node.actor_features = np.asarray(row, dtype=np.float64)
            node.actor_features.setflags(write=False)
        return nodes, actions
