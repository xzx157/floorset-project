"""Official gap-form score using references frozen from allowed input features."""

import hashlib
import json
import math
from dataclasses import asdict
import numpy as np

from ..v001_lp_geometry.objective import InputObjective
from ..v001_lp_geometry.checks import evaluate_soft_constraints
from .features import reference_features


class CalibratedObjective(InputObjective):
    def __init__(self, problem, model=None, *, references=None):
        super().__init__(problem)
        if references is None:
            if model is None:
                raise ValueError("a frozen reference model is required")
            ratios = model.predict(reference_features(problem))[0]
            self.wire_reference *= float(np.exp(np.clip(ratios[0], -8., 3.)))
            self.area_reference *= float(np.exp(np.clip(ratios[1], -2., 3.)))
        else:
            self.wire_reference, self.area_reference = map(float, references)
        if not all(math.isfinite(v) and v > 0 for v in (self.wire_reference, self.area_reference)):
            raise ValueError("references must be finite and positive")
        specification = dict(formula="official_gap_r1/v1", wire=self.wire_reference, area=self.area_reference)
        self.objective_id = "predicted_reference_gap/v1/" + hashlib.sha256(
            json.dumps(specification, sort_keys=True).encode()).hexdigest()

    def from_metrics(self, wire, area, relative):
        wire, area, relative = np.broadcast_arrays(np.asarray(wire), np.asarray(area), np.asarray(relative))
        quality = 1 + .5 * (np.maximum(wire / self.wire_reference - 1, 0)
                            + np.maximum(area / self.area_reference - 1, 0))
        return np.minimum(quality * np.exp(2 * np.clip(relative, 0, 1)), 9.999999)

    def measure(self, layout):
        wire = self.wire(layout)
        area = float(np.prod((layout[:, :2] + layout[:, 2:]).max(axis=0)
                             - layout[:, :2].min(axis=0))) if len(layout) else 0.
        soft = evaluate_soft_constraints(self.problem, layout)
        cost = float(self.from_metrics(wire, area, soft.violations_relative))
        return cost, soft, dict(wire=wire, bbox_area=area, **asdict(soft))
