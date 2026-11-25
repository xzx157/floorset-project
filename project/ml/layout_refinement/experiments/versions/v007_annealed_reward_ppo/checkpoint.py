"""Bind inference to the sizing configuration recorded by adapted PPO."""

from ..v003_topology_ppo.ppo import Policy
from ..v003_topology_ppo.search import SearchConfig
from ..v006_annealed_sizing.search import AnnealedTopologyRefiner
from ..v006_annealed_sizing.sizing import AnnealingConfig


def load_refiner(path):
    policy = Policy.load(path)
    if policy.metadata.get("reward_evaluator") != "v006_annealed_sizing":
        raise ValueError("expected a PPO checkpoint trained with the v006 reward evaluator")
    config = SearchConfig(**policy.metadata["search_config"])
    annealing = AnnealingConfig(**policy.metadata["annealing_config"])
    return AnnealedTopologyRefiner(policy, config, annealing=annealing)
