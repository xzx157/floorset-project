"""Masked set policy with separate normalized observations; exact NumPy PPO."""
import json
from pathlib import Path
import numpy as np
from ..v003_topology_ppo.ppo import Policy as PreviousPolicy, PPOTrainer,Transition
from .features import STATIC_FEATURES,ACTOR_FEATURES,STATE_FEATURES,context


class Policy(PreviousPolicy):
    format='ecbl_selection_ppo/v1'
    def __init__(self,seed=0,hidden=64,mean=None,scale=None):
        rng=np.random.default_rng(seed);self.parameters={};self.metadata={}
        for name,width in (('actor',len(ACTOR_FEATURES)),('critic',len(STATE_FEATURES))):
            self.parameters[name+'_w']=rng.normal(0,1/np.sqrt(width),(width,hidden))
            self.parameters[name+'_b']=np.zeros(hidden)
            self.parameters[name+'_out']=rng.normal(0,.05/np.sqrt(hidden),hidden)
        self.parameters['critic_offset']=np.zeros(1)
        self.mean=np.zeros(len(STATIC_FEATURES)) if mean is None else np.asarray(mean,dtype=float).copy()
        self.scale=np.ones(len(STATIC_FEATURES)) if scale is None else np.asarray(scale,dtype=float).copy()
        if self.mean.shape!=(len(STATIC_FEATURES),) or self.scale.shape!=self.mean.shape or not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or (self.scale<=0).any():
            raise ValueError('invalid observation normalization')

    def inputs(self,features,raw_costs,best,baseline,slots,lp,original_count):
        x=np.asarray(features,dtype=float)
        if x.shape!=(len(raw_costs),len(STATIC_FEATURES)) or not len(x) or lp not in (8,16) or slots<1 or not np.isfinite(x).all():
            raise ValueError('invalid live selection state')
        x=np.clip((x-self.mean)/self.scale,-8,8)
        c=context(raw_costs,best,baseline,slots,lp,original_count)
        return np.r_[x.mean(axis=0),x.max(axis=0),c],np.c_[x,np.tile(c,(len(x),1))]

    def save(self,path,metadata=None):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        info=dict(format=self.format,actor_features=ACTOR_FEATURES,state_features=STATE_FEATURES,
            metadata=self.metadata if metadata is None else metadata)
        with path.open('xb') as f:np.savez_compressed(f,info=json.dumps(info,allow_nan=False),mean=self.mean,scale=self.scale,**self.parameters)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            info=json.loads(str(z['info']))
            if info.get('format')!=cls.format or tuple(info.get('actor_features',()))!=ACTOR_FEATURES or tuple(info.get('state_features',()))!=STATE_FEATURES:
                raise ValueError('incompatible selection policy schema')
            if info['metadata'].get('training_split')!='training' or info['metadata'].get('reward')!='best_log_improvement/v1':
                raise ValueError('incompatible selection policy training target')
            result=cls(hidden=len(z['actor_b']),mean=z['mean'],scale=z['scale'])
            for name,target in result.parameters.items():
                if z[name].shape!=target.shape or not np.isfinite(z[name]).all():raise ValueError('invalid selection parameters')
                target[:]=z[name]
        result.metadata=info['metadata'];return result
