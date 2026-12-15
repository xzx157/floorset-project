"""Reuse the frozen v159 ECBL embedding in a bounded learned second stage."""

from pathlib import Path
import time
from types import FunctionType, SimpleNamespace

from project.ml.initial_placement.experiments.versions.v050_ecbl_slot_search import search as parent
from project.ml.initial_placement.experiments.versions.v159_boundary_slack import my_optimizer as baseline
from project.ml.layout_refinement.experiments.versions.v067_ecbl_room_q import policy, search
from project.scripts.experiment_store import checkpoint_paths


def _capture_slots():
    """Give the unchanged v050 routine an instance-local room decoder."""
    cached = SimpleNamespace(value=None)

    def from_layout(layout):
        cached.value = parent.ReferenceSlots.from_layout(layout)
        return cached.value

    original = parent.refine
    scope = dict(original.__globals__, ReferenceSlots=SimpleNamespace(from_layout=from_layout))
    run = FunctionType(original.__code__, scope, original.__name__, original.__defaults__)
    run.__kwdefaults__ = original.__kwdefaults__
    return run, cached


class MyOptimizer(baseline.MyOptimizer):
    def __init__(self, verbose=False):
        started = time.perf_counter()
        super().__init__(verbose)
        folder = Path(__file__).resolve().parent
        self.room_policy = policy.Policy.load(checkpoint_paths(folder)["stage_two"])
        self._parent_search, self._rooms = _capture_slots()
        self.initialization_seconds = time.perf_counter() - started

    def _refine_topology(self, problem, layout, prior_seconds, hint):
        self._rooms.value = None
        best, log = self._parent_search(problem, layout, prior_seconds, soft_hint=hint)
        if not any(log.get("soft_after", ())[:2]):
            return best, log
        # Never use the old subdivision after an accepted parent exchange.
        slots = self._rooms.value if best is layout else None
        result, stats = search.refine(problem, best, policy=self.room_policy,
                                      budget=self.room_policy.budget, slots=slots)
        return result, log | {"room_q": stats, "seconds": log["seconds"] + stats["seconds"]}
