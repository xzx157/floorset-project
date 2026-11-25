"""A fixed input-derived objective shared by geometry and outer search."""

from dataclasses import asdict
import hashlib
import json
import math

import numpy as np

from .checks import evaluate_soft_constraints


class InputObjective:
    def __init__(self, problem):
        self.problem = problem
        self.area_reference = float(problem.area_targets.sum()) or 1.0
        self.scale = math.sqrt(self.area_reference)
        weights = float(problem.b2b_connectivity[:, 2].sum() + problem.p2b_connectivity[:, 2].sum())
        self.wire_reference = self.scale * (weights if weights > 0 else 1.0)
        specification = {"formula": "(1+.5*(wire/Wref+area/Aref))*exp(2*Vrel)",
                         "Wref": self.wire_reference, "Aref": self.area_reference,
                         "boundary_epsilon": 1e-6, "shape_decimal_places": 4,
                         "grouping": "positive_edge_contact"}
        digest = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
        self.objective_id = "input_geometry/v1/" + digest

    def wire(self, layout):
        centers = layout[:, :2] + layout[:, 2:] / 2
        b2b = self.problem.b2b_connectivity
        p2b = self.problem.p2b_connectivity
        first, second = b2b[:, 0].astype(int), b2b[:, 1].astype(int)
        pins, blocks = p2b[:, 0].astype(int), p2b[:, 1].astype(int)
        return float((abs(centers[first] - centers[second]).sum(axis=1) * b2b[:, 2]).sum()
                     + (abs(self.problem.pins_pos[pins] - centers[blocks]).sum(axis=1) * p2b[:, 2]).sum())

    def measure(self, layout):
        wire = self.wire(layout)
        area = float(np.prod((layout[:, :2] + layout[:, 2:]).max(axis=0)
                             - layout[:, :2].min(axis=0))) if len(layout) else 0.0
        soft = evaluate_soft_constraints(self.problem, layout)
        cost = (1 + .5 * (wire / self.wire_reference + area / self.area_reference))
        cost *= math.exp(2 * soft.violations_relative)
        return float(cost), soft, {"wire": wire, "bbox_area": area, **asdict(soft)}
