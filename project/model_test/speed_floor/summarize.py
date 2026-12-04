"""Independently verify every official result and estimated time scenario."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'iccad2026contest')]
from iccad2026_evaluate import compute_cost,compute_total_score

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def stats(values):return dict(mean=statistics.mean(values),minimum=min(values),maximum=max(values),sample_std=statistics.stdev(values))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',required=True);a=p.parse_args()
    folder=ROOT/'project/model_test/speed_floor/a100'/a.batch
    config=json.loads((folder/'config.json').read_text());summary=json.loads((folder/'summary.json').read_text())
    monitor=json.loads((folder/'monitor.json').read_text())
    round_count=len(config['orders']);run_count=round_count*len(config['variants']);case_count=100*run_count
    assert not summary['foreign_gpu_process_detected'] and not summary['monitor_errors']
    assert all(not x.get('monitor_error') and not x.get('foreign_pids') and x.get('query_exit')==0 for x in monitor)
    for path,digest in config['sha256'].items():assert sha(ROOT/path)==digest,path
    for path,digest in config['external_backend']['files'].items():assert sha(Path(path))==digest,path
    medians={int(r['test_id']):float(r['median_runtime_s']) for r in csv.DictReader((ROOT/'project/docs/official/alpha_median_runtimes.csv').open(encoding='utf-8-sig'))}
    from project.model_test.timing_reference.score_scenarios import PRIMARY_SCALE
    scales={'strict_0.20':.2,'primary_final_estimate':PRIMARY_SCALE,'scale_0.35':.35,'scale_0.50':.5,'historical_alpha':1.}
    rows=[];run_scores=[];lookup={};comparison_keys=set()
    for run in summary['results']:
        root=ROOT/run['folder']
        for relative,key in [('run/summary.json','summary_sha256'),('run/diagnostics.json','diagnostics_sha256'),('run/solutions.json','solutions_sha256'),('scores/score_breakdown.json','score_sha256'),('estimated_final/scenarios.json','scenarios_sha256')]:assert sha(root/relative)==run[key]
        s=json.loads((root/'run/summary.json').read_text());d=json.loads((root/'run/diagnostics.json').read_text())
        sols=json.loads((root/'run/solutions.json').read_text())['solutions']
        comparison_keys.add(s['comparison_key'])
        scenario_record=json.loads((root/'estimated_final/scenarios.json').read_text())
        local=[];block_counts=[];scenarios={k:[] for k in scales}
        assert len(s['cases'])==len(d)==len(sols)==100
        for case,diag,sol in zip(s['cases'],d,sols):
            i=case['test_id'];assert i==diag['test_id']==sol['test_id']
            assert case['is_feasible'] and diag['is_feasible'] and case['rescore_consistent']
            assert all(r[0]>=0 and r[1]>=0 for r in sol['positions'])
            h,area,v=diag['hpwl_gap'],diag['area_gap'],diag['violations_relative']
            cost=compute_cost(h,area,v,1.,True)
            assert abs(cost-case['cost'])<1e-9
            local.append(cost);block_counts.append(case['block_count'])
            record=dict(round=run['round'],variant=run['variant'],test_id=i,blocks=case['block_count'],
                local_cost=cost,solve_seconds=case['runtime_seconds'],hpwl_gap=max(0.,h),area_gap=max(0.,area),v_relative=v,
                boundary=diag['boundary_violations'],grouping=diag['grouping_violations'],mib=diag['mib_violations'])
            for label,scale in scales.items():
                value=compute_cost(h,area,v,case['runtime_seconds']/max(.01,scale*medians[i]),True)
                scenarios[label].append(value);record[label]=value
            rows.append(record);lookup[run['round'],run['variant'],i]=record
        assert abs(compute_total_score(local,block_counts)-run['score']['official_local_score'])<1e-9
        scenario_values={k:compute_total_score(values,block_counts) for k,values in scenarios.items()}
        for label,value in scenario_values.items():assert abs(value-scenario_record['scores'][label]['score'])<1e-9
        run_scores.append(dict(round=run['round'],variant=run['variant'],local=compute_total_score(local,block_counts),
            seconds=sum(r['runtime_seconds'] for r in s['cases']),scenarios=scenario_values))
    assert len(run_scores)==run_count and len(rows)==case_count and len(comparison_keys)==1
    aggregate={}
    for variant in config['variants']:
        rs=[r for r in run_scores if r['variant']==variant];assert len(rs)==round_count
        aggregate[variant]=dict(local=stats([r['local'] for r in rs]),seconds=stats([r['seconds'] for r in rs]),
            scenarios={k:stats([r['scenarios'][k] for r in rs]) for k in scales},
            terms_mean={k:statistics.mean(r['score']['weighted_terms'][k] for r in summary['results'] if r['variant']==variant)
                        for k in next(r for r in summary['results'] if r['variant']==variant)['score']['weighted_terms']},
            violation_totals={k:sum(r['score']['violation_totals'][k] for r in summary['results'] if r['variant']==variant)
                              for k in next(r for r in summary['results'] if r['variant']==variant)['score']['violation_totals']})
    base=list(config['variants'])[0];acceptance={}
    for candidate in list(config['variants'])[1:]:
        paired=[]
        for i in range(100):
            costs={key:statistics.mean(lookup[rd,key,i]['local_cost'] for rd in range(1,round_count+1)) for key in (base,candidate)}
            paired.append(dict(test_id=i,baseline_cost_mean=costs[base],candidate_cost_mean=costs[candidate],delta=costs[candidate]-costs[base]))
        ratio=aggregate[candidate]['local']['mean']/aggregate[base]['local']['mean']
        timed_ratio=aggregate[candidate]['scenarios']['primary_final_estimate']['mean']/aggregate[base]['scenarios']['primary_final_estimate']['mean']
        acceptance[candidate]=dict(layout_ratio=ratio,primary_cost_ratio=timed_ratio,
            speed_ratio=aggregate[candidate]['seconds']['mean']/aggregate[base]['seconds']['mean'],
            primary_ratio_vs_previous_best=aggregate[candidate]['scenarios']['primary_final_estimate']['mean']/aggregate['reference_v124']['scenarios']['primary_final_estimate']['mean'],
            solve_target_seconds=aggregate['reference_v124']['seconds']['mean'], target_met=aggregate[candidate]['seconds']['mean']<aggregate['reference_v124']['seconds']['mean'],
            accepted=aggregate[candidate]['seconds']['mean']<aggregate['reference_v124']['seconds']['mean'] and ratio<=1.05 and timed_ratio<1. and aggregate[candidate]['scenarios']['primary_final_estimate']['mean']<aggregate['reference_v124']['scenarios']['primary_final_estimate']['mean'],
            casewise=dict(improved=sum(r['delta']< -1e-9 for r in paired),equal=sum(abs(r['delta'])<=1e-9 for r in paired),worse=sum(r['delta']>1e-9 for r in paired),maximum_regression=max(r['delta'] for r in paired)),paired_cases=paired)
    eligible=[k for k,v in acceptance.items() if v['accepted']]
    selected=min(eligible,key=lambda k:aggregate[k]['scenarios']['primary_final_estimate']['mean']) if eligible else 'reference_v124'
    result=dict(batch=a.batch,scope=f'{round_count} complete public100 rounds, final-time scenario, not hidden score',
        frozen_source_verified=True,common_official_comparison_key=next(iter(comparison_keys)),
        verified_cases=case_count,monitor_samples=len(monitor),foreign_gpu_process_detected=False,
        aggregates=aggregate,runs=run_scores,primary_time_scale=PRIMARY_SCALE,
        acceptance=acceptance,selected=selected,baseline=base)
    (folder/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    with (folder/'per_case.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:v for k,v in result.items() if k!='acceptance'},indent=2),flush=True)

if __name__=='__main__':main()
