"""Load new training semantics into the unchanged v032 topology-search class."""
from pathlib import Path
from project.scripts.experiment_store import sha256
from ..v010_soft_observation.policy import Policy
from ..v003_topology_ppo.search import SearchConfig
from ..v006_annealed_sizing.sizing import AnnealingConfig
from ..v013_calibrated_quality.models import Regressor
from ..v013_calibrated_quality.features import REFERENCE_FEATURES,POST_FEATURES
from ..v014_bounded_quality.models import Forest
from ..v015_deferred_quality.search import GuidedTopologyRefiner


def load_refiner(actor_path,reference_path,post_path,*,allow_parent=False,config=None):
    policy=Policy.load(actor_path);m=policy.metadata
    allowed={'v018_calibrated_graph'}|({'v006_annealed_sizing'} if allow_parent else set())
    if m.get('reward_evaluator') not in allowed:raise ValueError('unexpected topology PPO training target')
    reference=Regressor.load(reference_path,REFERENCE_FEATURES,'reference')
    forest=Forest.load(post_path,POST_FEATURES)
    if (forest.metadata['reference_model_sha256']!=sha256(Path(reference_path))
            or forest.metadata['search_config']!=m['search_config']
            or forest.metadata['annealing']!=m['annealing_config']):
        raise ValueError('frozen sizing/reference contract mismatch')
    if m.get('reward_evaluator')=='v018_calibrated_graph' and m.get('reference_sha256')!=sha256(Path(reference_path)):
        raise ValueError('new topology PPO uses a different reference model')
    return GuidedTopologyRefiner(policy,reference,forest,config,
        geometry_config=SearchConfig(**m['search_config']),annealing=AnnealingConfig(**m['annealing_config']))
