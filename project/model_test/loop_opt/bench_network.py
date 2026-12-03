"""Synthetic-input FP32 dispatch audit, never an end-to-end official score."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['freeze','unfrozen','cuda_graph'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();output=args.output.resolve()
    assert output.is_relative_to(ROOT/'project') and not output.exists()
    output.parent.mkdir(parents=True,exist_ok=True)
    import torch
    from project.ml.initial_placement.experiments.versions.v067_scripted_transformer.script_model import ScriptableTransformer
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(2026120312)
    ckpt=torch.load(ROOT/'project/ml/initial_placement/experiments/versions/v020_refined_reference/checkpoints/model.pt',map_location='cpu',weights_only=True)
    model=ScriptableTransformer(ckpt['config']).cuda().eval();model.load_state_dict(ckpt['model'])
    with torch.inference_mode():
        started=time.perf_counter()
        try:
            if args.mode=='cuda_graph':
                from project.ml.initial_placement.experiments.versions.v068_cuda_graph.graph_model import GraphTransformer
                scripted=GraphTransformer(model)
            else:
                for layer in model.modules():
                    if isinstance(layer,torch.nn.MultiheadAttention):layer.dropout=float(layer.dropout)
                    if isinstance(layer,torch.nn.Dropout):layer.p=float(layer.p)
                scripted=torch.jit.script(model)
                if args.mode=='freeze':scripted=torch.jit.freeze(scripted)
        except Exception as error:
            record=dict(supported=False,mode=args.mode,error=str(error));output.write_text(json.dumps(record,indent=2));print(json.dumps(record));return
        compile_seconds=time.perf_counter()-started;rows=[]
        for n,t in [(21,56),(70,112),(120,196),(120,512)]:
            batch=dict(features=torch.randn(1,t,24,device='cuda'),kinds=torch.randint(0,5,(1,t),device='cuda'),relations=torch.randn(1,t,t,5,device='cuda')*.01,padding=torch.zeros((1,t),dtype=torch.bool,device='cuda'),valid=torch.ones((1,n),dtype=torch.bool,device='cuda'))
            old=model(batch);new=scripted(batch)
            errors={key:float((old[key]-new[key]).abs().max()) for key in old}
            seconds={}
            for key,fn in [('eager',model),('scripted',scripted)]:
                for _ in range(3):fn(batch)
                torch.cuda.synchronize();started=time.perf_counter()
                for _ in range(20):fn(batch)
                torch.cuda.synchronize();seconds[key]=(time.perf_counter()-started)/20
            old=model(batch);new=scripted(batch)
            after={key:float((old[key]-new[key]).abs().max()) for key in old}
            rows.append(dict(n=n,tokens=t,max_abs_error=errors,after_warmup_error=after,seconds=seconds));print(json.dumps(rows[-1]),flush=True)
        record=dict(supported=True,mode=args.mode,compile_seconds=compile_seconds,precision='FP32',scope='Synthetic-input network-only audit',rows=rows)
        output.write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':main()
