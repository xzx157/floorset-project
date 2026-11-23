"""Independent counterfactual-table ablation after training-only model selection."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from project.ml.layout_refinement.experiments.versions.v017_selection_ppo.policy import Policy
from project.ml.layout_refinement.experiments.versions.v017_selection_ppo.train import evaluate
from project.scripts.experiment_store import sha256


def random_expectation(table,lp,slots):
    """Exact expected final winner; all ties are symmetric in random order."""
    costs=table['costs'][str(lp)];official=table['official_costs'][str(lp)]
    base=table['baseline_cost'];base_off=table['baseline_official_cost']
    if costs[0]<base:base,base_off=costs[0],official[0]
    groups={}
    for c,o in zip(costs[1:],official[1:]):groups.setdefault(c,[]).append(o)
    n=len(costs)-1;slots=min(slots,n);den=math.comb(n,slots)
    choose=lambda a:math.comb(a,slots) if a>=slots else 0
    seen=0;expected=0.;expected_off=0.
    for c,values in sorted(groups.items()):
        if c>=base:break
        probability=(choose(n-seen)-choose(n-seen-len(values)))/den
        expected+=probability*c;expected_off+=probability*float(np.mean(values));seen+=len(values)
    remaining=choose(n-seen)/den
    return expected+remaining*base,expected_off+remaining*base_off


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,required=True)
    p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--checkpoints',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('choose a new report')
    configs=[json.loads((p/'config.json').read_text()) for p in (a.training,a.validation)]
    if [c['split'] for c in configs]!=['training','validation']:raise ValueError('incorrect split roles')
    for k in ('feature_names','geometry','annealing','fast_limit','pool_limit','raw_window','raw_keep','reference_sha256','initial_cap'):
        if configs[0][k]!=configs[1][k]:raise ValueError('incompatible table collection: '+k)
    read=lambda p:[json.loads(s) for s in (p/'tables.jsonl').read_text().splitlines()]
    training,validation=read(a.training),read(a.validation)
    if {t['group'] for t in training}&{t['group'] for t in validation}:raise ValueError('whole-problem overlap')
    rows=[t for t in validation if not t['censored'] and t['root']['actual_lp']==16 and len(t['features'])>=7]
    report=json.loads((a.checkpoints/'report.json').read_text())
    best=lambda stage:min((t for t in report['trials'] if t['stage']==stage),key=lambda t:(t['weighted_official_cost'],t['steps']))['name']
    variants={'raw':('initial','raw'),'random':('initial','random'),'warm':(report['best_warm']['name'],'greedy'),
        'ppo_cold':(best('cold'),'greedy'),'ppo_warm':(best('warmppo'),'greedy'),'selected':('selected','greedy')}
    evidence={};scores={}
    for name,(checkpoint,method) in variants.items():
        model=Policy.load(a.checkpoints/(checkpoint+'.npz'))
        result=evaluate(rows,model,method);scores[name]=result['rows']
        if name=='random':
            by_group={t['group']:t for t in rows}
            for r in result['rows']:
                r['cost'],r['official_cost']=random_expectation(by_group[r['group']],r['lp'],r['slots'])
            weights=np.exp(np.array([r['blocks'] for r in result['rows']])/12)
            result['weighted_official_cost']=float(np.average([r['official_cost'] for r in result['rows']],weights=weights))
        by_budget={}
        for lp in (8,16):
            for slots in (1,3,5):
                r=[r for r in result['rows'] if r['lp']==lp and r['slots']==slots]
                by_budget[f'{lp}lp_{slots+1}finalists']=float(np.average([x['official_cost'] for x in r],weights=np.exp(np.array([x['blocks'] for x in r])/12)))
        evidence[name]=dict(checkpoint=checkpoint,sha256=sha256(a.checkpoints/(checkpoint+'.npz')),
            weighted_official_cost=result['weighted_official_cost'],by_budget=by_budget)
    pairs={}
    for baseline in ('raw','random','warm'):
        deltas=np.array([b['official_cost']-a['official_cost'] for a,b in zip(scores[baseline],scores['selected'])])
        pairs[baseline]=dict(relative_percent=100*(evidence['selected']['weighted_official_cost']/evidence[baseline]['weighted_official_cost']-1),
            wins=int((deltas < -1e-8).sum()),ties=int((abs(deltas)<=1e-8).sum()),losses=int((deltas>1e-8).sum()))
    # Available oracle headroom: informational only, never a deployment selector.
    oracle=[];calibrated_winner=[];weights=[]
    for t in rows:
        for lp in (8,16):
            costs=t['costs'][str(lp)];best=min(range(len(costs)),key=lambda i:costs[i])
            calibrated_winner.append(t['baseline_official_cost'] if t['baseline_cost']<=costs[best] else t['official_costs'][str(lp)][best])
            oracle.append(min([t['baseline_official_cost'],*t['official_costs'][str(lp)]]));weights.append(np.exp(t['blocks']/12))
    out=dict(validation_problems=len(rows),excluded_validation_tables=len(validation)-len(rows),variants=evidence,paired_vs_selected=pairs,
        oracle_all_pool_weighted_official_cost=float(np.average(oracle,weights=weights)),
        all_pool_calibrated_winner_official_cost=float(np.average(calibrated_winner,weights=weights)),
        selection_source_sha256=sha256(a.checkpoints/'report.json'),validation_tables_sha256=sha256(a.validation/'tables.jsonl'),
        actual_geometry_evaluated_before_policy_training=True,replay_is_not_live_lp_execution=True)
    out['random_baseline']='exact uniform without-replacement expectation; protected raw winner first'
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out),flush=True)


if __name__=='__main__':main()
