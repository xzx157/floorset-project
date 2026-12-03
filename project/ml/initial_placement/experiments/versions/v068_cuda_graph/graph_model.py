"""Replay FP32 inference at padded static shapes; no real-case initialization."""
import torch
from torch import nn

class GraphTransformer(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model
        self.graphs={}
        device=next(model.parameters()).device
        for tokens in (256,512):
            batch=dict(features=torch.zeros((1,tokens,24),device=device),
                kinds=torch.zeros((1,tokens),dtype=torch.long,device=device),
                relations=torch.zeros((1,tokens,tokens,5),device=device),
                padding=torch.zeros((1,tokens),dtype=torch.bool,device=device),
                valid=torch.ones((1,120),dtype=torch.bool,device=device))
            stream=torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(3):model(batch)
            stream.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                output=model(batch)
            torch.cuda.current_stream(device).wait_stream(stream)
            self.graphs[tokens]=(graph,batch,output)

    def forward(self,batch):
        tokens=batch['features'].shape[1];n=batch['valid'].shape[1]
        if tokens>512 or n>120 or batch['features'].shape[0]!=1:
            return self.model(batch)
        size=256 if tokens<=256 else 512
        graph,static,output=self.graphs[size]
        static['features'].zero_();static['features'][:,:tokens].copy_(batch['features'])
        static['kinds'].zero_();static['kinds'][:,:tokens].copy_(batch['kinds'])
        static['relations'].zero_();static['relations'][:,:tokens,:tokens].copy_(batch['relations'])
        static['padding'].fill_(True);static['padding'][:,:tokens].copy_(batch['padding'])
        static['valid'].fill_(False);static['valid'][:,:n].copy_(batch['valid'])
        graph.replay()
        return dict(centers=output['centers'][:,:n],log_ratios=output['log_ratios'][:,:tokens],
            directions=output['directions'][:,:n,:n],contacts=output['contacts'][:,:n,:n])
