"""Export a paired baseline and v050 result through the official v050 entry."""

import json
import os
from pathlib import Path
import time

from project.ml.initial_placement.experiments.versions.v050_ecbl_slot_search.my_optimizer import (
    MyOptimizer as SlotOptimizer,
)


class MyOptimizer(SlotOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        self.trace = Path(os.environ["FLOORSET_TIMING_TRACE"])

    def _refine_topology(self, problem, layout, prior_seconds, hint):
        started = time.perf_counter()
        output, work = super()._refine_topology(problem, layout, prior_seconds, hint)
        output_positions = [tuple(row) for row in output.tolist()]
        with_search = time.perf_counter() - started + prior_seconds
        started = time.perf_counter()
        base_positions = [tuple(row) for row in layout.tolist()]
        baseline = time.perf_counter() - started + prior_seconds
        record = {
            "blocks": problem.block_count,
            "v049": {"positions": base_positions, "seconds": baseline},
            "v050": {"positions": output_positions, "seconds": with_search},
            "search": work,
        }
        with self.trace.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        return output, work
