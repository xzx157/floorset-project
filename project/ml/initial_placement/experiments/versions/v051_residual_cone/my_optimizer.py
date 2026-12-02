"""Add one guarded residual cone solve to the v050 pipeline."""

import time

from project.ml.initial_placement.experiments.versions.v049_timed_contact_repair.geometry import (
    refine as refine_geometry,
)
from project.ml.initial_placement.experiments.versions.v050_ecbl_slot_search.my_optimizer import (
    MyOptimizer as RoomOptimizer,
)
from project.ml.initial_placement.experiments.versions.v051_residual_cone.geometry import refine
from project.ml.layout_refinement.geometry import ProblemInput


class MyOptimizer(RoomOptimizer):
    def _after_room_exchange(self, problem, layout, neural, prior_seconds, hint):
        return refine(problem, layout, neural, prior_seconds, hint=hint)

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        if not block_count:
            self.last_diagnostics = None
            return []
        args = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                pins_pos, constraints, target_positions)
        self._synchronize()
        started = time.perf_counter()
        initial = self.legalizer.solve(*args)
        self._synchronize()
        legalize_seconds = time.perf_counter() - started
        problem = ProblemInput.from_solve(*args)
        neural = initial.diagnostics["neural_rectangles"]
        layout, geometry = refine_geometry(problem, initial.layout, neural, time.perf_counter() - started)
        hint = None if geometry["fallback"] else geometry["repair"]["soft_after"]
        layout, room = self._refine_topology(problem, layout, time.perf_counter() - started, hint)
        layout, cone = self._after_room_exchange(problem, layout, neural, time.perf_counter() - started,
                                                 room.get("soft_after", hint))
        self.last_diagnostics = {**geometry, "ecbl": room, "residual_cone": cone,
                                 "legalize_seconds": legalize_seconds,
                                 "initialization_seconds": self.initialization_seconds}
        if self.verbose:
            print(f"Residual cone: {cone}")
        return [tuple(row) for row in layout.tolist()]
