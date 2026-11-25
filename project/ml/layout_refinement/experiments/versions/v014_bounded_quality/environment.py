"""Bounded component forecasts and a training-selected ensemble disagreement cost."""

import numpy as np
from ..v013_calibrated_quality.environment import CalibratedEnvironment as PreviousEnvironment
from ..v011_guided_topology.screening import Snapshot
from .models import predicted_components


class CalibratedEnvironment(PreviousEnvironment):
    def rank(self, nodes):
        if not nodes or self.post_model is None or self.initial_metrics is None:
            return
        residuals = self.post_model.tree_predictions(self.observations(nodes))
        physical = predicted_components([node.raw_metrics for node in nodes], residuals)
        costs = self.objective.from_metrics(physical[:, :, 0], physical[:, :, 1], physical[:, :, 2])
        mean, spread = costs.mean(axis=0), costs.std(axis=0)
        risk = float(self.post_model.metadata.get("risk", 0.))
        if not 0 <= risk <= 10:
            raise ValueError("invalid ensemble disagreement penalty")
        for node, metrics, score, uncertainty in zip(nodes, physical.mean(axis=0), mean + risk * spread, spread):
            node.predicted_metrics = metrics
            node.prediction_spread = float(uncertainty)
            score = (1 - self.blend) * node.raw_cost + self.blend * float(score)
            node.snapshot = Snapshot(score, node.snapshot.features, node.snapshot.boundary_misses)
