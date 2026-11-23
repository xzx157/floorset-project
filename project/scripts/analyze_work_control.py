"""Paired costs and problem-cluster bootstrap; keep incomplete runs visible."""
import argparse
import json
from pathlib import Path
import numpy as np
from project.scripts.experiment_store import sha256


def compare(rows,a,b):
    # Seeds/repeats remain together when bootstrapping an original problem.
    cases=sorted({r['case'] for r in rows})
    av=np.array([np.mean([r['results'][a]['official_cost'] for r in rows if r['case']==c]) for c in cases])
    bv=np.array([np.mean([r['results'][b]['official_cost'] for r in rows if r['case']==c]) for c in cases])
    weights=np.exp(np.array([next(r['blocks'] for r in rows if r['case']==c) for c in cases])/12)
    rng=np.random.default_rng(20261123)
    pick=rng.integers(len(cases),size=(4000,len(cases)))
    ra=np.sum(av[pick]*weights[pick],axis=1)/np.sum(weights[pick],axis=1)
    rb=np.sum(bv[pick]*weights[pick],axis=1)/np.sum(weights[pick],axis=1)
    deltas=np.array([r['results'][b]['official_cost']-r['results'][a]['official_cost'] for r in rows])
    return dict(baseline=a,candidate=b,relative_percent=float((np.average(bv,weights=weights)/np.average(av,weights=weights)-1)*100),
        wins=int((deltas < -1e-8).sum()),ties=int((np.abs(deltas)<=1e-8).sum()),losses=int((deltas>1e-8).sum()),
        problem_clusters=len(cases),bootstrap95_relative_percent=np.percentile((rb/ra-1)*100,[2.5,97.5]).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('output must be new')
    summary=json.loads(a.input.read_text(encoding='utf-8'))
    rows=summary['records'];methods=list(summary['aggregate'])
    evidence=dict(aggregate=summary['aggregate'],pairs=[compare(rows,methods[i],methods[j]) for i in range(len(methods)) for j in range(i+1,len(methods))],
        source_summary_sha256=sha256(a.input),analyzer_sha256=sha256(Path(__file__)))
    if summary.get('mode')=='fixed':
        evidence['fixed_work_audit']=dict(
            all_complete=all(r['results'][m]['fixed_work_complete'] for r in rows for m in methods),
            lp_counts={m:sorted({r['results'][m]['lp_calls'] for r in rows}) for m in methods},
            size_trial_counts={m:sorted({r['results'][m]['size_trials'] for r in rows}) for m in methods},
            fast_score_counts={m:sorted({r['results'][m]['graph']['fast_scores'] for r in rows if r['results'][m]['graph']}) for m in methods},
            censored_prefix_passes={m:sum(r['results'][m]['prefix_censored'] for r in rows) for m in methods})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print(json.dumps(evidence),flush=True)


if __name__=='__main__':main()
