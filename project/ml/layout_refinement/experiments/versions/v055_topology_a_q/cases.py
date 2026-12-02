"""Use the frozen Transformer legalizer and audited internal data."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

import numpy as np

from project.scripts.experiment_store import sha256
from ..v048_operator_q.cases import Case, DATA_ROOT, PROJECT, REFERENCE_MODEL, SCALES
from ..v052_legalize_topology_geometry_ab.pipeline import TransformerLegalizer
from ..v053_topology_a_ranker.collection import build_case, selected_cases


@dataclass(frozen=True)
class LegalizedCase:
    case: Case
    layout: np.ndarray
    neural: np.ndarray
    seconds: float
    layout_sha256: str


class LegalizedCases:
    def __init__(self, root, split, scales, per_scale, seed):
        self.data, self.selected = selected_cases(root, split, scales, per_scale, seed)
        started = time.perf_counter()
        self.solver = TransformerLegalizer()
        self.initialization_seconds = time.perf_counter() - started
        self.source = {
            "initial": "transformer_legalize_only/v1",
            "split": split,
            "device": str(self.solver.device),
            "stage_one_checkpoint_sha256": self.solver.checkpoint_sha256,
            "legalizer_entry_sha256": sha256(Path(__file__).parent.parent
                                              / "v052_legalize_topology_geometry_ab/pipeline.py"),
            "manifest_sha256": sha256(root / "manifest.json"),
            "split_audit_sha256": self.data.split_audit_sha256,
        }

    def __iter__(self):
        for shard, index in self.selected:
            case, args = build_case(self.data, shard, index)
            result = self.solver.solve(*args)
            if result.schema_version != "legalize_only/v1":
                raise ValueError("topology training requires the pre-A legalizer output")
            layout = np.ascontiguousarray(result.layout, dtype=np.float64)
            yield LegalizedCase(case, layout, np.asarray(result.diagnostics["neural_rectangles"]),
                                float(result.diagnostics["seconds"]),
                                hashlib.sha256(layout.tobytes()).hexdigest())
