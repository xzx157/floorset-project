"""Execute the existing FP32 weights with unfrozen TorchScript."""
import torch
from project.ml.initial_placement.experiments.versions.v067_scripted_transformer.script_model import ScriptableTransformer

def prepare(original,device):
    model=ScriptableTransformer(original.config).to(device).eval()
    model.load_state_dict(original.state_dict())
    with torch.inference_mode():
        for layer in model.modules():
            if isinstance(layer,torch.nn.MultiheadAttention):layer.dropout=float(layer.dropout)
            if isinstance(layer,torch.nn.Dropout):layer.p=float(layer.p)
        scripted=torch.jit.script(model)
        n,t=64,128
        dummy=dict(features=torch.zeros((1,t,24),device=device),kinds=torch.zeros((1,t),dtype=torch.long,device=device),relations=torch.zeros((1,t,t,5),device=device),padding=torch.zeros((1,t),dtype=torch.bool,device=device),valid=torch.ones((1,n),dtype=torch.bool,device=device))
        for _ in range(3):scripted(dummy)
    return scripted
