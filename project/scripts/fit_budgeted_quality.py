"""Select budget-aware forecasts on whole held-out training problems only."""
import argparse
import json
from pathlib import Path
import numpy as np
from project.scripts.benchmark_work_control import ROOT,V
from project.scripts.experiment_store import sha256
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import POST_FEATURES
from project.ml.layout_refinement.experiments.versions.v014_bounded_quality.models import Forest,predicted_components
from project.ml.layout_refinement.experiments.versions.v016_work_control.engine import CAPS,BUDGET_FEATURES
from project.ml.layout_refinement.experiments.versions.v016_work_control.model import TARGET


def scores(model,rows,blend=1.,risk=0.,old=False):
    x=np.array([r['features'][:-1] if old else r['features'] for r in rows])
    physical=predicted_components([r['raw_metrics'] for r in rows],model.tree_predictions(x))
    refs=np.array([r['predicted_references'] for r in rows])
    c=np.minimum((1+.5*np.maximum(physical[:,:,:2]/refs-1,0).sum(axis=2))*np.exp(2*physical[:,:,2]),9.999999)
    return (1-blend)*np.array([r['calibrated_raw_cost'] for r in rows])+blend*(c.mean(axis=0)+risk*c.std(axis=0))


def ranking(rows,predicted):
    by_cap={}
    for cap in CAPS:
        groups={}
        for r,p in zip(rows,predicted):
            if r['cap']==cap:groups.setdefault(r['group'],[]).append((r,float(p)))
        one=[];three=[];weights=[]
        for group in groups.values():
            truth=lambda v:float(v[0]['actual_cost']) if v[0]['actual_cost'] is not None else 10.
            ordered=sorted(group,key=lambda v:(v[1],v[0]['rank']))
            best=min(map(truth,group))
            one.append(truth(ordered[0])-best)
            three.append(min(map(truth,ordered[:3]))-best)
            weights.append(np.exp(group[0][0]['blocks']/12))
        by_cap[str(cap)]=dict(top1_regret=float(np.average(one,weights=weights)),top3_regret=float(np.average(three,weights=weights)),
            problems=len(groups),censored=sum(r['censored'] for r in rows if r['cap']==cap))
    return dict(by_cap=by_cap,selection_loss=float(np.mean([v['top1_regret']+.5*v['top3_regret'] for v in by_cap.values()])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,required=True)
    p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args()
    if any(f.exists() or not f.resolve().is_relative_to(ROOT/'project') for f in (a.output,a.report)):
        p.error('choose new project files')
    configs=[json.loads((d/'config.json').read_text(encoding='utf-8')) for d in (a.training,a.validation)]
    if [c['split'] for c in configs]!=['training','validation']:raise ValueError('wrong split roles')
    for key in ('actor_sha256','reference_sha256','search_config','annealing','feature_names','pool','budget_grid','initial_cap','per_lp_seconds'):
        if configs[0][key]!=configs[1][key]:raise ValueError('collection mismatch: '+key)
    read=lambda d:[json.loads(s) for s in (d/'records.jsonl').read_text(encoding='utf-8').splitlines()]
    train,validation=read(a.training),read(a.validation)
    if {r['group'] for r in train}&{r['group'] for r in validation}:raise ValueError('problem overlap')
    heldout=set()
    for n in sorted({r['blocks'] for r in train}):
        groups=sorted({r['group'] for r in train if r['blocks']==n})
        if len(groups)<3:raise ValueError('need at least three training problems per scale')
        heldout.add(groups[-1])
    fit=[r for r in train if r['group'] not in heldout and r['target'] is not None]
    check=[r for r in train if r['group'] in heldout]
    x=np.array([r['features'] for r in fit]);y=np.array([r['target'] for r in fit])
    trials=[]
    for depth,leaf in ((3,16),(4,8),(5,4)):
        model=Forest.fit(x,y,BUDGET_FEATURES,max_depth=depth,min_leaf=leaf)
        for blend in (0.,.5,1.):
            for risk in (0.,1.):
                evidence=ranking(check,scores(model,check,blend,risk))
                trials.append(dict(max_depth=depth,min_leaf=leaf,blend=blend,risk=risk,**evidence))
    selected=min(trials,key=lambda r:(r['selection_loss'],-r['min_leaf'],-r['risk'],r['blend']))
    metadata=dict(role='post_sizing',training_split='training',target=TARGET,budget_grid=CAPS,
        reference_model_sha256=configs[0]['reference_sha256'],actor_sha256=configs[0]['actor_sha256'],
        search_config=configs[0]['search_config'],annealing=configs[0]['annealing'],initial_cap=configs[0]['initial_cap'],
        heldout_training_groups=sorted(heldout),training_records_sha256=sha256(a.training/'records.jsonl'),
        blend=selected['blend'],risk=selected['risk'],selection='six whole training problems; mean over LP caps of size-weighted top1 + .5 top3 regret',
        per_lp_seconds=configs[0]['per_lp_seconds'],pool=configs[0]['pool'])
    valid=[r for r in train if r['target'] is not None]
    model=Forest.fit(np.array([r['features'] for r in valid]),np.array([r['target'] for r in valid]),BUDGET_FEATURES,
        max_depth=selected['max_depth'],min_leaf=selected['min_leaf'],metadata=metadata)
    old=Forest.load(V/'v014_bounded_quality/checkpoints/post_sizing_forest_20261123.npz',POST_FEATURES)
    evaluation={}
    for split,rows in (('training',train),('validation',validation)):
        rmse={}
        for cap in CAPS:
            successful=[r for r in rows if r['cap']==cap and r['target'] is not None]
            target=np.array([r['target'] for r in successful])
            pred=model.predict(np.array([r['features'] for r in successful]))
            rmse[str(cap)]=dict(budgeted=np.sqrt(((pred-target)**2).mean(axis=0)).tolist(),raw=np.sqrt((target**2).mean(axis=0)).tolist(),rows=len(successful))
        evaluation[split]=dict(raw=ranking(rows,[r['calibrated_raw_cost'] for r in rows]),
            previous_16lp=ranking(rows,scores(old,rows,old.metadata['blend'],old.metadata['risk'],old=True)),
            budgeted=ranking(rows,scores(model,rows,metadata['blend'],metadata['risk'])),component_rmse=rmse)
    model.save(a.output)
    report=dict(model_sha256=sha256(a.output),model_metadata=model.metadata,selected=selected,training_trials=trials,evaluation=evaluation,
        training_collection=configs[0],validation_collection=configs[1],validation_records_sha256=sha256(a.validation/'records.jsonl'),
        source_sha256=sha256(Path(__file__)))
    a.report.parent.mkdir(parents=True,exist_ok=True)
    a.report.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(model_sha256=report['model_sha256'],selected=selected,evaluation=evaluation)),flush=True)


if __name__=='__main__':main()
