"""Apply explicit estimated final-time scenarios using the unchanged official cost."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'iccad2026contest')]
from iccad2026_evaluate import compute_cost,compute_total_score

PRIMARY_SCALE=25.17/96.4282608

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    assert out.is_relative_to(ROOT/'project') and not out.exists()
    summary=json.loads(a.summary.read_text(encoding='utf-8'))
    diagnostics=json.loads(a.summary.with_name('diagnostics.json').read_text(encoding='utf-8'))
    alpha=ROOT/'project/docs/official/alpha_median_runtimes.csv'
    assert hashlib.sha256(alpha.read_bytes()).hexdigest()=='804c3432febb88a8f8ee0a8c0ede4b4598a5cf3c109d68de6a6ca86f05d211bd'
    medians={int(r['test_id']):float(r['median_runtime_s']) for r in csv.DictReader(alpha.open(encoding='utf-8-sig'))}
    assert len(summary['cases'])==len(diagnostics)==100
    rows=[];scores={}
    for name,scale in [('strict_0.20',.2),('primary_final_estimate',PRIMARY_SCALE),('scale_0.35',.35),('scale_0.50',.5),('historical_alpha',1.)]:
        costs=[];blocks=[];floor=0
        for case,d in zip(summary['cases'],diagnostics):
            i=case['test_id'];assert i==d['test_id']
            denominator=medians[i]*scale
            ratio=case['runtime_seconds']/max(.01,denominator)
            cost=compute_cost(d['hpwl_gap'],d['area_gap'],d['violations_relative'],ratio,d['is_feasible'])
            factor=max(.7,max(.01,ratio)**.3)
            floor+=factor==.7;costs.append(cost);blocks.append(case['block_count'])
            rows.append(dict(scenario=name,alpha_scale=scale,test_id=i,estimated_median_seconds=denominator,
                solve_seconds=case['runtime_seconds'],runtime_ratio=ratio,time_factor=factor,cost=cost))
        scores[name]=dict(alpha_scale=scale,reference_sum_seconds=sum(medians.values())*scale,
            score=compute_total_score(costs,blocks),time_floor_cases=floor)
    out.mkdir(parents=True)
    (out/'scenarios.json').write_text(json.dumps(dict(label='Estimated scenarios, not official final medians or hidden-set scores',
        primary_assumption='Uniform per-case speedup, fastest published alpha top-five / fastest published final top-three',
        alpha_fastest_in_top_five_seconds=96.4282608,final_fastest_in_top_three_seconds=25.17,
        scores=scores,source_summary_sha256=hashlib.sha256(a.summary.read_bytes()).hexdigest()),indent=2)+'\n')
    with (out/'per_case.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(scores),flush=True)

if __name__=='__main__':main()
