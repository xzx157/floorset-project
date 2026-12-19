"""Instrument a separate process. Keep all replays outside the measured pipeline."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from project.ml.initial_placement.experiments.versions.v160_ecbl_room_q import my_optimizer as frozen
from project.ml.layout_refinement.experiments.versions.v067_ecbl_room_q import search


class MyOptimizer(frozen.MyOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        predict = self.legalizer.model
        legalize = self.legalizer.solve
        parent_search = self._parent_search

        def timed(batch):
            self._synchronize()
            start = perf_counter()
            prediction = predict(batch)
            self._synchronize()
            self.forward = perf_counter() - start
            return prediction

        def observe_legal(*args, **kwargs):
            initial = legalize(*args, **kwargs)
            self.initial = initial.layout
            return initial

        def observe_parent(problem, layout, *args, **kwargs):
            best, log = parent_search(problem, layout, *args, **kwargs)
            self.root = (problem, layout, best, self._rooms.value if best is layout else None)
            return best, log

        self.legalizer.model = timed
        self.legalizer.solve = observe_legal
        self._parent_search = observe_parent

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        start = perf_counter()
        result = super().solve(block_count, area_targets, b2b_connectivity, p2b_connectivity,
                               pins_pos, constraints, target_positions)
        total = perf_counter() - start
        if not block_count:
            return result
        problem, geometry, parent, slots = self.root
        info = self.last_diagnostics
        ecbl = info["ecbl"]
        q = ecbl.get("room_q")
        room = q["seconds"] if q else 0.
        parts = dict(forward=self.forward, legalization=info["legalize_seconds"] - self.forward,
                     geometry=info["geometry_seconds"], exchange=ecbl["seconds"] - room,
                     room=room)
        parts["other"] = total - sum(parts.values())
        rule = parent
        stats = {}
        if q:
            assert self.room_policy.budget == 12
            rule, stats = search.refine(problem, parent, policy=None, budget=12, slots=slots)
            replay, check = search.refine(problem, parent, policy=self.room_policy, budget=12, slots=slots)
            assert np.array_equal(replay, result)
            assert stats["actions"] == q["actions"] == check["actions"]
            assert (check["accepted"], check["trials"]) == (q["accepted"], q["trials"])
        else:
            assert np.array_equal(parent, result)
        record = dict(n=int(block_count), total=total, times=parts, init=self.initialization_seconds,
                      q=q or {}, rule=stats, legal=self.initial.tolist(), geometry=geometry.tolist(),
                      parent=parent.tolist(), ordered=rule.tolist(), final=result)
        if "FLOORSET_TRACE" in os.environ:
            with Path(os.environ["FLOORSET_TRACE"]).open("a", encoding="utf8") as f:
                print(json.dumps(record, default=lambda x: x.item(), allow_nan=False), file=f)
        return result
