"""Recheck original checkpoints on all geometry-disjoint internal layouts only."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from torch.utils.data import DataLoader
from project.ml.initial_placement.transformer_dataset import LayoutDataset


def initialize_worker(_):
    torch.set_num_threads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT/'project'):
        parser.error('Choose a new output file inside project/')
    if torch.cuda.device_count()!=1:
        parser.error('Expose exactly one GPU')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    package = 'project.ml.initial_placement.experiments.versions.v004_compact'
    data_root = ROOT/'project/ml/initial_placement/data/transformer'
    data = LayoutDataset(data_root, 'validation', package=package)
    loader = DataLoader(data,batch_size=128,shuffle=False,num_workers=4,
                        collate_fn=importlib.import_module('.input',package).collate,
                        worker_init_fn=initialize_worker,pin_memory=True)
    model_class = importlib.import_module('.model',package).PlacementTransformer
    objective = importlib.import_module('.loss',package).objective
    args.output.parent.mkdir(parents=True,exist_ok=True)
    rule = dict(criterion='Minimum fixed geometry_weight=1 loss, mean of nonshuffled batches, on every clean internal held-out example; no public inputs or gradients.',
                examples=len(data),batch_size=128,excluded_shared_geometry_examples=data.excluded_validation_layouts,
                candidates=[dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in args.candidates],
                split_audit_sha256=hashlib.sha256((data_root/'split_audit.json').read_bytes()).hexdigest())
    args.output.with_suffix('.rule.json').write_text(json.dumps(rule,indent=2)+'\n',encoding='utf-8')
    results=[]
    for path in args.candidates:
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        model=model_class(checkpoint['config']).cuda().eval()
        model.load_state_dict(checkpoint['model'])
        sums={};batches=0;start=time.perf_counter()
        with torch.inference_mode():
            for batch in loader:
                batch={k:v.cuda(non_blocking=True) for k,v in batch.items()}
                with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                    prediction=model(batch)
                _,metrics=objective(prediction,batch,1.)
                for k,v in metrics.items():sums[k]=sums.get(k,0.)+v
                batches+=1
        record=dict(path=str(path),epoch=checkpoint['epoch'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    clean_internal_metrics={k:v/batches for k,v in sums.items()},seconds=time.perf_counter()-start)
        results.append(record)
        print(json.dumps(record),flush=True)
        del model,checkpoint
        torch.cuda.empty_cache()
    best=min(results,key=lambda r:r['clean_internal_metrics']['loss'])
    report=rule|dict(results=results,selected=best,public_data_read=False,gradient_updates=0)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('SELECTED',json.dumps(best),flush=True)


if __name__=='__main__':
    main()
