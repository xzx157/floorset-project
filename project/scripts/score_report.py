"""Report official scoring terms using fixed published alpha per-case medians."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'iccad2026contest')]
import numpy as np
from iccad2026_evaluate import compute_cost,compute_total_score

ALPHA_SHA256='804c3432febb88a8f8ee0a8c0ede4b4598a5cf3c109d68de6a6ca86f05d211bd'
ALPHA_URL='https://drive.google.com/file/d/1bo0VBOLZ0yrW8OIKv3vT6gaf3bIb_aZD/view'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--medians',type=Path,default=ROOT/'project/docs/official/alpha_median_runtimes.csv')
    parser.add_argument('--allow-legacy-negative',action='store_true',help='Audit old records without claiming Q19 compliance')
    args=parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT/'project'):
        parser.error('Choose a new report directory inside project/')
    if hashlib.sha256(args.medians.read_bytes()).hexdigest()!=ALPHA_SHA256:
        parser.error('Median CSV is not the pinned public alpha table; hidden beta rows cannot substitute')
    summary=json.loads(args.summary.read_text(encoding='utf-8'))
    diagnostic=json.loads(args.summary.with_name('diagnostics.json').read_text(encoding='utf-8'))
    solutions=json.loads(args.summary.with_name('solutions.json').read_text(encoding='utf-8'))['solutions']
    medians={int(r['test_id']):float(r['median_runtime_s']) for r in csv.DictReader(args.medians.open(encoding='utf-8-sig'))}
    cases=summary['cases']
    if [r['test_id'] for r in cases]!=list(range(100)) or any(r['block_count']!=r['test_id']+21 for r in cases):
        parser.error('Alpha reference requires all 100 matching public cases, not a private size-matched suite')
    assert len(diagnostic)==len(solutions)==100 and len(medians)==100
    weights=np.exp((np.array([r['block_count'] for r in cases])-120)/12.)
    weights/=weights.sum()
    rows=[]
    for case,d,solution,weight in zip(cases,diagnostic,solutions,weights):
        i=case['test_id']
        assert d['test_id']==solution['test_id']==i
        assert bool(case['is_feasible'])==bool(d['is_feasible'])
        negative=any(r[0]<0 or r[1]<0 for r in solution['positions'])
        if negative and not args.allow_legacy_negative:
            parser.error(f'Case {i} has negative coordinates, violating official Q19')
        h=max(0.,d['hpwl_gap']);a=max(0.,d['area_gap']);v=d['violations_relative']
        q=1+.5*(h+a);p=math.exp(2*v)
        ratio=case['runtime_seconds']/max(.01,medians[i])
        t=max(.7,max(.01,ratio)**.3)
        local=compute_cost(d['hpwl_gap'],d['area_gap'],v,1.,d['is_feasible'])
        alpha=compute_cost(d['hpwl_gap'],d['area_gap'],v,ratio,d['is_feasible'])
        assert math.isclose(local,case['cost'],rel_tol=1e-9,abs_tol=1e-9)
        rows.append(dict(test_id=i,blocks=case['block_count'],feasible=bool(d['is_feasible']),nonnegative=not negative,
            overlap_violations=d['overlap_violations'],area_violations=d['area_violations'],
            dimension_violations=d['dimension_violations'],fixed_violations=d['fixed_violations'],preplaced_violations=d['preplaced_violations'],
            hpwl=d['hpwl_total'],reference_hpwl=d['hpwl_baseline'],hpwl_gap_raw=d['hpwl_gap'],hpwl_gap=h,
            bbox_area=d['bbox_area'],reference_area=d['bbox_area_baseline'],area_gap_raw=d['area_gap'],area_gap=a,
            boundary_violations=d['boundary_violations'],grouping_violations=d['grouping_violations'],mib_violations=d['mib_violations'],
            total_soft_violations=d['total_soft_violations'],n_soft=d['max_possible_violations'],v_relative=v,quality_factor=q,violation_factor=p,
            solve_seconds=case['runtime_seconds'],alpha_median_seconds=medians[i],runtime_ratio=ratio,time_factor=t,
            local_cost=local,alpha_reference_cost=alpha,normalized_weight=float(weight),weighted_contribution=float(weight*alpha)))
    blocks=[r['blocks'] for r in rows]
    local=compute_total_score([r['local_cost'] for r in rows],blocks)
    alpha=compute_total_score([r['alpha_reference_cost'] for r in rows],blocks)
    assert math.isclose(local,summary['total_score'],rel_tol=1e-9,abs_tol=1e-9)
    terms=['hpwl_gap','area_gap','v_relative','quality_factor','violation_factor','time_factor','runtime_ratio']
    weighted={name:sum(r['normalized_weight']*r[name] for r in rows) for name in terms}
    quality_only=sum(r['normalized_weight']*(r['quality_factor'] if r['feasible'] else 10.) for r in rows)
    floor_score=compute_total_score([compute_cost(r['hpwl_gap_raw'],r['area_gap_raw'],r['v_relative'],.01,r['feasible']) for r in rows],blocks)
    seconds=np.array([r['solve_seconds'] for r in rows])
    report=dict(label='Public alpha fixed-historical-median reference estimate, not an organizer leaderboard entry',
        median_source=ALPHA_URL,median_sha256=ALPHA_SHA256,official_local_score=local,alpha_reference_score=alpha,
        cases=100,feasible=sum(r['feasible'] for r in rows),nonnegative_cases=sum(r['nonnegative'] for r in rows),
        solve_time=dict(total=float(seconds.sum()),mean=float(seconds.mean()),median=float(np.median(seconds)),
                        p95=float(np.percentile(seconds,95)),maximum=float(seconds.max())),
        alpha_medians_total=sum(medians.values()),time_factor_floor_cases=sum(r['time_factor']==.7 for r in rows),
        weighted_terms=weighted,violation_totals={name:sum(r[name] for r in rows) for name in
            ['boundary_violations','grouping_violations','mib_violations']},
        score_stages=dict(quality_only=quality_only,with_soft_penalties_runtime_neutral=local,
                          with_alpha_runtime=alpha,soft_penalty_effect=local-quality_only,runtime_effect=alpha-local,
                          current_layout_all_time_factors_at_floor=floor_score,remaining_time_factor_cost=alpha-floor_score),
        notes=['Weighted means of factors must not be multiplied together; the official score averages per-case products.',
               'Library and checkpoint initialization are outside solve; all solve work is included.',
               'Historical medians are fixed and machine differences remain. Hidden beta medians are not used.'],
        source_run=summary['run_id'],summary_sha256=hashlib.sha256(args.summary.read_bytes()).hexdigest(),
        evaluator_sha256=hashlib.sha256((ROOT/'iccad2026contest/iccad2026_evaluate.py').read_bytes()).hexdigest())
    args.output.mkdir(parents=True)
    (args.output/'score_breakdown.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    with (args.output/'per_case.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
