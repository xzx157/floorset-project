"""Matched raw-frontier control for the post-legalization topology pipeline."""

from pathlib import Path
import time

from iccad2026_evaluate import FloorplanOptimizer
from project.ml.initial_placement.experiments.versions.v041_topology_a_q import my_optimizer as topology
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import load_reference_model
from project.ml.layout_refinement.experiments.versions.v052_legalize_topology_geometry_ab.pipeline import (
    TransformerLegalizer,
)
from project.scripts.experiment_store import checkpoint_paths


class RawPriority:
    def choose(self, features, mask):
        return 0


class MyOptimizer(topology.MyOptimizer):
    checkpoint_directory = Path(__file__).resolve().parent

    def __init__(self, verbose=False):
        FloorplanOptimizer.__init__(self, verbose)
        started = time.perf_counter()
        paths = checkpoint_paths(self.checkpoint_directory)
        self.legalizer = TransformerLegalizer(paths["stage_one"])
        self.reference = load_reference_model(paths["reference"])
        self.policy = self.load_policy(paths)
        self._synchronize()
        self.initialization_seconds = time.perf_counter() - started
        self.last_diagnostics = None

    @staticmethod
    def load_policy(paths):
        return RawPriority()
