"""Verify the scalar module tests and report official local cost and paired counts."""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DATA = HERE / 'evidence'
STAGE = ['control', 'wire', 'shape', 'contact_group', 'membership', 'global', 'mst', 'single', 'scanline']
SEARCH = ['parent', 'ecbl', 'block', 'strips']


def scores(directory=DATA):
    audit = json.loads((directory/'modules.json').read_text())
    path = directory/'modules.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == audit['csv_sha256']
    assert not audit['foreign'] and audit['hashes_rechecked'] and audit['ecbl_exact_replays'] == 300
    assert audit['control_matches_prior'] == 100
    for key, file in [('launcher', HERE/'module_run.py'), ('replay', HERE/'module_replay.py'),
                      ('entry', HERE.parents[1]/'ml/initial_placement/experiments/versions/report_modules/my_optimizer.py')]:
        assert hashlib.sha256(file.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == audit[key+'_sha256']
    paired = DATA/'paired.csv'
    if not paired.exists():
        paired = HERE/'runs/report01/export/paired.csv'
    with paired.open() as f:
        prior = {(int(x['test_id']), int(x['repeat'])): x for x in csv.DictReader(f)}
    rows = defaultdict(dict)
    with path.open() as f:
        for row in csv.DictReader(f):
            k, i, r = row['variant'], int(row['test_id']), int(row['repeat'])
            assert (i, r) not in rows[k] and int(row['blocks']) == i + 21
            assert 0 <= int(row['accepted']) <= int(row['trials']) <= 12
            assert int(row['feasible']) == 1
            prev_key = {'parent':'parent', 'ecbl':'ordered'}.get(k)
            if prev_key:
                assert abs(float(row['cost']) - float(prior[i, r][prev_key])) < 1.e-8
            rows[k][i, r] = row
    assert set(rows) == set(STAGE + SEARCH)
    weights = [math.exp((i - 99)/12) for i in range(100)]
    result, cases = {}, {}
    for k in STAGE + SEARCH:
        data = rows[k]
        rounds = (1,) if k in STAGE else (1, 2, 3)
        assert set(data) == {(i,r) for i in range(100) for r in rounds}
        cases[k] = [mean(float(data[i,r]['cost']) for r in rounds) for i in range(100)]
        ref = 'control' if k in STAGE else 'ecbl'
        if k == 'parent':
            ref = k
        delta = [v - u for v, u in zip(cases[k], cases[ref])]
        cost = sum(w*c for w,c in zip(weights, cases[k])) / sum(weights)
        assert math.isfinite(cost)
        counts = {h:sum(int(x[h]) for x in data.values())
                  for h in ('feasible','boundary','grouping','mib','actions','trials','accepted','starts')}
        result[k] = dict(cost=cost, change=cost - result.get(ref, {'cost':cost})['cost'],
                         worse=sum(d>1.e-6 for d in delta), better=sum(d< -1.e-6 for d in delta), **counts)
    return result


if __name__ == '__main__':
    for name, row in scores(Path(sys.argv[1]) if len(sys.argv)>1 else DATA).items():
        print(f"{name:14} {row['cost']:.8f} {row['change']:+.8f}  "
              f"worse/better {row['worse']}/{row['better']}  valid {row['feasible']}  "
              f"soft {row['boundary']}/{row['grouping']}/{row['mib']}  starts {row['starts']}  "
              f"accepted/tried/menu {row['accepted']}/{row['trials']}/{row['actions']}")
