"""FP16 neural execution only; original checkpoint and FP64 legalization."""
from pathlib import Path
import torch
from project.ml.initial_placement.experiments.versions.v125_skip_zero_work.runtime import SpeedOptimizer

class HalfForward(torch.nn.Module):
    def __init__(self,model):
        super().__init__();self.model=model.half()
    def forward(self,batch):
        return self.model({key:(value.half() if key in ("features","relations") else value) for key,value in batch.items()})

class MyOptimizer(SpeedOptimizer):
    def __init__(self,verbose=False):
        super().__init__(Path(__file__).resolve().parent,verbose)
        assert self.legalizer.device.type=="cuda"
        self.legalizer.model=HalfForward(self.legalizer.model).eval()
        device=self.legalizer.device
        with torch.inference_mode():
            batch=dict(features=torch.zeros((1,128,24),device=device),kinds=torch.zeros((1,128),dtype=torch.long,device=device),relations=torch.zeros((1,128,128,5),device=device),padding=torch.zeros((1,128),dtype=torch.bool,device=device),valid=torch.ones((1,64),dtype=torch.bool,device=device))
            for _ in range(3):self.legalizer.model(batch)
        self._synchronize()
