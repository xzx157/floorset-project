"""Adaptive geometry and the same FP32 Transformer executed as TorchScript."""
from pathlib import Path
import time
import torch
from project.ml.initial_placement.experiments.versions.v059_compiled_pipeline.runtime import ConfiguredOptimizer
from project.ml.initial_placement.experiments.versions.v067_scripted_transformer.script_model import ScriptableTransformer
from project.ml.initial_placement.experiments.versions.v067_scripted_transformer.prepare import compile_model

class MyOptimizer(ConfiguredOptimizer):
    def __init__(self,verbose=False):
        started=time.perf_counter()
        super().__init__(Path(__file__).resolve().parent,verbose)
        original=self.legalizer.model
        model=ScriptableTransformer(original.config).to(self.legalizer.device).eval()
        model.load_state_dict(original.state_dict())
        with torch.inference_mode():
            for layer in model.modules():
                if isinstance(layer,torch.nn.MultiheadAttention):layer.dropout=float(layer.dropout)
                if isinstance(layer,torch.nn.Dropout):layer.p=float(layer.p)
            scripted=torch.jit.script(model)
            n,t=64,128;device=self.legalizer.device
            dummy=dict(features=torch.zeros((1,t,24),device=device),kinds=torch.zeros((1,t),dtype=torch.long,device=device),relations=torch.zeros((1,t,t,5),device=device),padding=torch.zeros((1,t),dtype=torch.bool,device=device),valid=torch.ones((1,n),dtype=torch.bool,device=device))
            for _ in range(3):scripted(dummy)
        self.legalizer.model=scripted
        self._synchronize()
        self.initialization_seconds=time.perf_counter()-started
