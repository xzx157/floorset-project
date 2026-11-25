"""v011 proposals and actor observations with a separate quality ranking score."""

import numpy as np
from ..v011_guided_topology.environment import GuidedEnvironment
from ..v011_guided_topology.screening import Snapshot
from .features import reference_features, post_features
from .objective import CalibratedObjective


class CalibratedEnvironment(GuidedEnvironment):
    def __init__(self, problem, initial, extend_factor, reference_model, post_model=None,
                 topology=None, *, objective=None):
        super().__init__(problem, initial, extend_factor, topology)
        self.objective = CalibratedObjective(problem, reference_model) if objective is None else objective
        self.input_features = reference_features(problem)
        self.post_model = post_model
        self.blend = float(post_model.metadata.get("blend", 1.)) if post_model is not None else 0.
        if not 0 <= self.blend <= 1:
            raise ValueError("invalid trained prediction blend")
        self.initial_metrics = None
        self._raw_score(self.root)

    def _raw_score(self, node):
        # Actor features continue to use the original v010 scales and semantics.
        features = node.snapshot.features
        wire = np.expm1(features[4]) * self.screen.objective.wire_reference
        area = np.expm1(features[3]) * self.screen.objective.area_reference
        node.raw_metrics = (float(wire), float(area), float(features[12]))
        node.raw_cost = float(self.objective.from_metrics(*node.raw_metrics))
        node.snapshot = Snapshot(node.raw_cost, features, node.snapshot.boundary_misses)

    def _node(self, topology, raw, depth, origin):
        node = super()._node(topology, raw, depth, origin)
        if hasattr(self, "input_features"):
            self._raw_score(node)
        return node

    def set_baseline(self, layout):
        _, soft, metrics = self.objective.measure(layout)
        self.initial_metrics = (metrics["wire"], metrics["bbox_area"], soft.violations_relative)
        self.rank([self.root])

    def observations(self, nodes):
        if self.initial_metrics is None:
            raise ValueError("complete initial sizing before predicting candidate quality")
        return np.stack([post_features(self.problem, node, self.initial_metrics, self.objective,
                                       self.input_features) for node in nodes])

    def rank(self, nodes):
        if not nodes or self.post_model is None or self.initial_metrics is None:
            return
        predictions = self.post_model.predict(self.observations(nodes))
        if predictions.shape != (len(nodes), 3) or not np.isfinite(predictions).all():
            raise ValueError("invalid post-sizing component prediction")
        physical = np.array([node.raw_metrics for node in nodes])
        physical[:, :2] *= np.exp(np.clip(predictions[:, :2], -4., 4.))
        physical[:, 2] = np.clip(physical[:, 2] + predictions[:, 2], 0, 1)
        scores = self.objective.from_metrics(*physical.T)
        for node, metrics, score in zip(nodes, physical, scores):
            node.predicted_metrics = metrics
            score = (1 - self.blend) * node.raw_cost + self.blend * float(score)
            node.snapshot = Snapshot(score, node.snapshot.features, node.snapshot.boundary_misses)

    def candidates(self, *args, **kwargs):
        nodes, actions = super().candidates(*args, **kwargs)
        self.rank(nodes)
        return nodes, actions
