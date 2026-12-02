"""Fit a small ridge cost proxy using training shards and fixed Transformer only."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from project.ml.initial_placement.transformer_dataset import LayoutDataset


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',default='v020_refined_reference')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT/'project'):
        parser.error('Choose a new output file inside project/')
    torch.set_num_threads(2);torch.manual_seed(20261011)
    package='project.ml.initial_placement.experiments.versions.'+args.version
    encode=importlib.import_module(package+'.input');net=importlib.import_module(package+'.model')
    decode=importlib.import_module(package+'.output').decode
    proxy=importlib.import_module(package+'.proxy')
    folder=ROOT/'project/ml/initial_placement/experiments/versions'/args.version
    checkpoint=torch.load(folder/'checkpoints/model.pt',map_location='cpu',weights_only=True)
    device=torch.device('cuda:0');model=net.PlacementTransformer(checkpoint['config']).to(device)
    model.load_state_dict(checkpoint['model']);model.eval()
    records={}
    with torch.inference_mode():
        for split in ['training','validation']:
            data=LayoutDataset(ROOT/'project/ml/initial_placement/data/transformer',split,
                               limit=1024 if split=='validation' else None,package=package)
            indices=[i for i,(_,layout) in enumerate(data.indices) if layout in (0,16,32,48,64,80)] if split=='training' else list(range(len(data)))
            rows=[];targets=[];area_targets=[];sources=[]
            for start in range(0,len(indices),32):
                chosen=indices[start:start+32];samples=[data[i] for i in chosen]
                batch={k:v.to(device) for k,v in encode.collate(samples).items()}
                prediction=model(batch);rectangles=decode(prediction,batch).cpu().numpy()
                for j,(i,sample) in enumerate(zip(chosen,samples)):
                    shard_id,layout=data.indices[i];shard=data.shards[shard_id];n=sample['n'];scale=float(sample['scale'])
                    block=shard[0][layout];valid=block[:,0]>0
                    areas=block[valid,0].numpy().astype(float);flags=block[valid,1:].numpy().astype(float)
                    b2b,p2b,pins=[shard[k][layout].numpy().astype(float) for k in (1,2,3)]
                    rows.append(proxy.features(rectangles[j,:n]*scale,areas,flags,b2b,p2b,pins))
                    q=proxy.LayoutQuality(areas,flags,b2b,p2b,pins)
                    metrics=shard[6][layout].reshape(-1)
                    wire=float(metrics[-2]+metrics[-1]);total=float(q.weights.sum()+q.pin_weights.sum())
                    targets.append(np.log(max(wire/max(total*np.sqrt(areas.sum()),1e-12),1e-8)))
                    area_targets.append(np.log(float(metrics[0])/areas.sum()))
                    sources.append((data.records[shard_id]['sha256'],layout))
                if start%512==0:print(json.dumps(dict(split=split,processed=min(start+32,len(indices)),total=len(indices))),flush=True)
            records[split]=(np.array(rows),np.array(targets),sources,np.array(area_targets))
            del data
    x,y,_,area_y=records['training'];mean=x.mean(0);scale=np.maximum(x.std(0),.01)
    z=(x-mean)/scale;intercept=float(y.mean());ridge=.01
    coefficients=np.linalg.solve(z.T@z+ridge*np.eye(z.shape[1]),z.T@(y-intercept))
    evaluation={}
    constant=np.log(.29732468724250793)
    for split,(x,y,sources,_) in records.items():
        pred=intercept+((x-mean)/scale)@coefficients
        evaluation[split]=dict(layouts=len(y),log_rmse=float(np.sqrt(np.mean((pred-y)**2))),
                               constant_log_rmse=float(np.sqrt(np.mean((constant-y)**2))),
                               mean_absolute_relative_error=float(np.mean(abs(np.exp(pred-y)-1))),
                               source_selection_sha256=hashlib.sha256(json.dumps(sources).encode()).hexdigest())
    calibration=json.loads((folder/'PROXY_CALIBRATION.json').read_text())
    calibration['reference_proxy']=dict(features=proxy.FEATURES,mean=mean.tolist(),scale=scale.tolist(),
        intercept=intercept,coefficients=coefficients.tolist(),ridge=ridge,evaluation=evaluation,
        training_selection='Each training shard layouts0/16/32/48/64/80; 3000 training examples; fixed Transformer only',
        validation_selection='1024 deterministic clean internal examples, never in the regression fit',
        checkpoint_sha256=hashlib.sha256((folder/'checkpoints/model.pt').read_bytes()).hexdigest(),
        dataset_manifest_sha256='41cc7e88c1c433067dfa5a22179f3ef19915479aa40f9f2d6b77ce96c4bd1c62')
    area_intercept=float(area_y.mean())
    area_coefficients=np.linalg.solve(z.T@z+ridge*np.eye(z.shape[1]),z.T@(area_y-area_intercept))
    area_evaluation={}
    for split,(x,_,sources,ay) in records.items():
        pred=area_intercept+((x-mean)/scale)@area_coefficients
        area_evaluation[split]=dict(layouts=len(ay),log_rmse=float(np.sqrt(np.mean((pred-ay)**2))),
            constant_log_rmse=float(np.sqrt(np.mean((area_intercept-ay)**2))),
            mean_absolute_relative_error=float(np.mean(abs(np.exp(pred-ay)-1))))
    calibration['area_proxy']=dict(features=proxy.FEATURES,mean=mean.tolist(),scale=scale.tolist(),
        intercept=area_intercept,coefficients=area_coefficients.tolist(),ridge=ridge,evaluation=area_evaluation,
        training_selection=calibration['reference_proxy']['training_selection'],
        validation_selection=calibration['reference_proxy']['validation_selection'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(calibration,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(wire=evaluation,area=area_evaluation)),flush=True)


if __name__=='__main__':main()
