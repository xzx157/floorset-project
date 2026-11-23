"""Curate training and live controls; keep all raw geometry and tables local."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from project.scripts.benchmark_work_control import ROOT,V
from project.scripts.analyze_work_control import compare
from project.scripts.experiment_store import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoints',type=Path,required=True)
    p.add_argument('--training',type=Path,required=True)
    p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--fixed',type=Path,required=True)
    p.add_argument('--timed',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    if any((a.output_dir/n).exists() for n in ('MODEL.json','EVALUATION.json')):p.error('reports must be new')
    report=json.loads((a.checkpoints/'report.json').read_text())
    assert sha256(a.checkpoints/'selected.npz')==report['selected_sha256']
    for name,digest in report['source_sha256'].items():assert sha256(V/'v017_selection_ppo'/name)==digest,name
    with np.load(a.checkpoints/'initial.npz',allow_pickle=False) as initial,np.load(a.checkpoints/'selected.npz',allow_pickle=False) as final:
        change={name:float(np.linalg.norm(final[name]-initial[name])) for name in ('actor_w','actor_out','critic_w','critic_out')}
        parameters=sum(final[name].size for name in final.files if name.startswith(('actor_','critic_')))
    data={}
    for split,folder in (('training',a.training),('validation',a.validation)):
        tables=[json.loads(s) for s in (folder/'tables.jsonl').read_text().splitlines()]
        data[split]=dict(problems=len(tables),candidates=sum(len(t['features']) for t in tables),lp_calls=sum(t['lp_calls'] for t in tables),
            censored_prefixes=sum(t['censored'] for t in tables),scale_counts=dict(Counter(t['blocks'] for t in tables)),
            tables_sha256=sha256(folder/'tables.jsonl'))
    history=[json.loads(s) for s in (a.checkpoints/'training.jsonl').read_text().splitlines()]
    training_diagnostics={}
    for stage in ('cold','warmppo'):
        rows=[r for r in history if r['stage']==stage]
        training_diagnostics[stage]=dict(updates=len(rows),transitions=sum(r['transitions'] for r in rows),
            mean_normalized_entropy=float(np.mean([r['normalized_entropy'] for r in rows])),
            mean_kl=float(np.mean([r['approximate_kl'] for r in rows])),max_kl=max(r['approximate_kl'] for r in rows),
            positive_reward_fraction=float(np.mean([r['positive_reward_fraction'] for r in rows])),
            final_value_mse=rows[-1]['value_mse'])
    model=dict(**report,independent_geometry_data=data,parameter_count=parameters,parameter_change_from_initial=change,
        diagnostics=training_diagnostics,actor_inputs=94,critic_inputs=178,hidden=64)
    evaluation={}
    for name,folder in (('fixed',a.fixed),('timed',a.timed)):
        s=json.loads((folder/'summary.json').read_text());rows=s['records']
        audit=dict(same_graph_all_pairs=all(len({r['graph']['cache_sha256'] for r in row['results'].values()})==1 for row in rows),
            lp_counts={m:sorted({r['results'][m]['lp_calls'] for r in rows}) for m in ('raw','warm','ppo')},
            size_trial_counts={m:sorted({r['results'][m]['size_trials'] for r in rows}) for m in ('raw','warm','ppo')},
            failures={m:dict(sum((Counter(p['failures']) for r in rows for p in r['results'][m]['passes']),Counter())) for m in ('raw','warm','ppo')},
            censored_passes={m:sum(p['censored'] for r in rows for p in r['results'][m]['passes']) for m in ('raw','warm','ppo')})
        evaluation[name]=dict(aggregate=s['aggregate'],pairs=[compare(rows,'raw','ppo'),compare(rows,'warm','ppo')],audit=audit,
            source_summary_sha256=sha256(folder/'summary.json'),records=[dict(case=r['case'],blocks=r['blocks'],seed=r['seed'],
                costs={m:r['results'][m]['official_cost'] for m in ('raw','warm','ppo')}) for r in rows])
    a.output_dir.mkdir(parents=True,exist_ok=True)
    (a.output_dir/'MODEL.json').write_text(json.dumps(model,indent=2,allow_nan=False),encoding='utf-8')
    (a.output_dir/'EVALUATION.json').write_text(json.dumps(evaluation,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(training_diagnostics=training_diagnostics,parameter_change=change,evaluation=evaluation)),flush=True)


if __name__=='__main__':main()
