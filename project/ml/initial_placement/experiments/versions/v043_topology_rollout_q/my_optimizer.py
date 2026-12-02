"""Use the calibrated terminal-advantage policy in the matched topology solver."""

from pathlib import Path

from project.ml.initial_placement.experiments.versions.v042_topology_a_raw import my_optimizer as baseline
from project.ml.layout_refinement.experiments.versions.v056_topology_rollout_q.policy import RolloutPolicy


class MyOptimizer(baseline.MyOptimizer):
    checkpoint_directory = Path(__file__).resolve().parent

    @staticmethod
    def load_policy(paths):
        return RolloutPolicy.load(paths["topology_q"])
