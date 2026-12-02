"""Measure v050 and v051 on the same terminal v050 layout."""

import json
import os
from pathlib import Path
import time

from project.ml.initial_placement.experiments.versions.v051_residual_cone import my_optimizer as optimizer


class MyOptimizer(optimizer.MyOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        self.trace = Path(os.environ["FLOORSET_TIMING_TRACE"])

    def _after_room_exchange(self, problem, layout, neural, prior_seconds, hint):
        started = time.perf_counter()
        output, work = super()._after_room_exchange(problem, layout, neural, prior_seconds, hint)
        if self.verbose:
            output_positions = [tuple(row) for row in output.tolist()]
            with_cone = time.perf_counter() - started + prior_seconds
            started = time.perf_counter()
            baseline_positions = [tuple(row) for row in layout.tolist()]
            baseline = time.perf_counter() - started + prior_seconds
            record = {
                "blocks": problem.block_count,
                "v050": {"positions": baseline_positions, "seconds": baseline},
                "v051": {"positions": output_positions, "seconds": with_cone},
                "search": work,
            }
            with self.trace.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, allow_nan=False) + "\n")
        return output, work
