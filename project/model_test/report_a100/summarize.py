"""Build every comparison from public scalar CSVs using only the standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

def ordered_sum(values):
    """Preserve the server's left-to-right accumulation on Python 3.12 and newer."""
    total = 0
    for value in values:
        total += value
    return total


ROOT = Path(__file__).resolve().parent
STAGES = ('legal', 'geometry', 'parent', 'ordered', 'final')
PARTS = ('forward', 'legalization', 'geometry', 'exchange', 'room', 'other')
BANDS = [(21, 40), (41, 60), (61, 80), (81, 100), (101, 120)]
WEIGHTS = [math.exp((n-120)/12) for n in range(21, 121)]
WEIGHTS = [w/ordered_sum(WEIGHTS) for w in WEIGHTS]


def read(path, audit):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == audit['export'][path.name]
    with path.open(encoding='utf-8') as f:
        return [{k: v if k in ('variant', 'q_kind', 'rule_kind') else float(v)
                 for k, v in row.items()} for row in csv.DictReader(f)]


def weighted(rows, key):
    weights = [WEIGHTS[int(x['test_id'])] for x in rows]
    return ordered_sum(w*r[key] for w, r in zip(weights, rows))/ordered_sum(weights)


def compare(left, right):
    diffs = [mean(x['local_cost'] for x in left if x['test_id'] == i) -
             mean(x['local_cost'] for x in right if x['test_id'] == i) for i in range(100)]
    wins, losses = ordered_sum(x < -1e-6 for x in diffs), ordered_sum(x > 1e-6 for x in diffs)
    return dict(better=wins, tied=100-wins-losses, worse=losses,
                delta=ordered_sum(w*d for w, d in zip(WEIGHTS, diffs)))


def by_stage(rows, name):
    return [dict(local_cost=x[name], test_id=x['test_id']) for x in rows]


def formal(rows):
    times = [ordered_sum(x['solve_seconds'] for x in rows if x['repeat'] == r) for r in range(1, 4)]
    costs = [weighted([x for x in rows if x['repeat'] == r], 'local_cost') for r in range(1, 4)]
    parts = ['boundary_violations', 'grouping_violations', 'mib_violations']
    assert len(rows) == 300
    for x in rows:
        assert math.isclose(x['normalized_weight'], WEIGHTS[int(x['test_id'])])
        assert math.isclose(x['local_cost'], min(9.999999, x['quality_factor']*x['violation_factor']))
        assert math.isclose(x['estimate'], min(9.999999, x['local_cost']*x['time_factor']))
    return dict(repeats=times, cost_per_repeat=costs, seconds=mean(times), sd=stdev(times),
                cost_sd=stdev(costs), clean=ordered_sum(not any(x[p] for p in parts) for x in rows),
                soft=[int(ordered_sum(x[p] for x in rows)) for p in parts],
                floor=ordered_sum(x['time_factor'] == .7 for x in rows),
                **{k:weighted(rows,k) for k in ('local_cost','hpwl_gap','area_gap','quality_factor',
                                               'violation_factor','time_factor','estimate','alpha_reference_cost')})


def analyze(folder):
    audit = json.loads((folder / 'audit.json').read_text())
    public = read(folder / 'public.csv', audit)
    paired = read(folder / 'paired.csv', audit)
    groups = {k:[x for x in public if x['variant'] == k] for k in ('v160','laplacian','rule')}
    assert len(public) == 900 and len(paired) == 300
    for rows in [*groups.values(), paired]:
        assert [(r['repeat'], r['test_id'], r['blocks']) for r in rows] == [
            (rep, i, i+21) for rep in range(1,4) for i in range(100)]
    stats = {k:formal(rows) for k,rows in groups.items()}
    comp = {k:compare(groups['v160'],groups[k]) for k in ('laplacian','rule')}
    for x in paired:
        assert x['q_actions'] == x['rule_actions'] and max(x['rule_trials'],x['q_trials']) <= 12
        assert math.isclose(ordered_sum(x[p if p != 'geometry' else 'geometry_s'] for p in PARTS),x['total'])
    paired_stats = {k:dict(cost=weighted(paired,k),
                   soft=[int(ordered_sum(x[k+'_'+p] for x in paired)) for p in 'bgm']) for k in STAGES}
    counts = {k:int(ordered_sum(x[k] for x in paired)) for k in
              ('triggered','q_actions','q_trials','rule_trials','q_accepted','rule_accepted')}
    counts['nonempty'] = ordered_sum(x['q_actions']>0 for x in paired)
    for right in ('parent','ordered'):
        counts['final_vs_'+right] = compare(by_stage(paired,'final'),by_stage(paired,right))
    bins = {}
    for lo, hi in [*BANDS, (21,120)]:
        sub = [x for x in paired if lo <= x['blocks'] <= hi]
        normal = [x for x in groups['v160'] if lo <= x['blocks'] <= hi]
        bins[f'{lo}-{hi}'] = dict(weight=ordered_sum(WEIGHTS[lo-21:hi-20]),
            seconds=ordered_sum(x['solve_seconds'] for x in normal)/3,
            local_cost=weighted(normal,'local_cost'),
            stages={k:ordered_sum(x[k if k != 'geometry' else 'geometry_s'] for x in sub)/3 for k in PARTS},
            stage_costs={k:weighted(sub,k) for k in STAGES},
            q_accept=int(ordered_sum(x['q_accepted'] for x in sub)),
            rule_accept=int(ordered_sum(x['rule_accepted'] for x in sub)))
    result = dict(formal=stats, v160_vs=comp, profiles=paired_stats, probes=counts, bands=bins,
                  example=next(x for x in paired if x['repeat']==1 and x['test_id']==57))
    return json.dumps(result, indent=2, allow_nan=False)+'\n'


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'evidence'
    (folder/'summary.json').write_text(analyze(folder), encoding='utf8', newline='\n')
