"""Score each saved stage; vary only the discrete hosts on the same search parents."""
import csv
import json
import math
import os
import sys
from pathlib import Path

from run import COURSE, ROOT, HERE, ENV, sha, write

os.environ.update(ENV)
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(COURSE/'environments/a100-official-deps'), str(ROOT), str(ROOT/'iccad2026contest')]

import numpy as np
import torch
from iccad2026_evaluate import ContestEvaluator, evaluate_solution
from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.initial_placement.experiments.versions.v050_ecbl_slot_search.slots import ReferenceSlots
from project.ml.layout_refinement.experiments.versions.v067_ecbl_room_q.search import refine


def slots(layout, strips):
    """Occupied rectangles alone, or plus empty vertical slabs cut at block edges."""
    low = layout[:, :2]
    high = low + layout[:, 2:]
    if not strips:
        return ReferenceSlots(low, high)
    cuts = np.unique(np.r_[low[:, 0], high[:, 0]])
    bottom, top = low[:, 1].min(), high[:, 1].max()
    empty = []
    for left, right in zip(cuts[:-1], cuts[1:]):
        if right - left <= 1.e-6:
            continue
        ids = np.flatnonzero((low[:, 0] < right) & (high[:, 0] > left))
        y = bottom
        for i in ids[np.argsort(low[ids, 1])]:
            if low[i, 1] > y + 1.e-6:
                empty.append((left, y, right, low[i, 1]))
            y = max(y, high[i, 1])
        if top > y + 1.e-6:
            empty.append((left, y, right, top))
    extra = np.asarray(empty).reshape(-1, 4)
    return ReferenceSlots(np.vstack((low, extra[:, :2])), np.vstack((high, extra[:, 2:])))


def read(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()][-100:]


def main():
    os.umask(0o077)
    path = HERE/'runs'/sys.argv[1]
    assert path.parent == HERE/'runs' and path.name not in ('.','..')
    audit = read(path/'ok.json')
    raw = path/'full/trace.jsonl'
    main_run = records(raw)
    reference = read(path/'full/run/summary.json')['cases']
    parents = [HERE/f'runs/report01/r{r}/profile/trace.jsonl' for r in (1,2,3)]
    profiles = list(map(records, parents))
    assert all(len(rows) == 100 for rows in [main_run, reference, *profiles])
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    evaluator = ContestEvaluator(str(ROOT), verbose=False)
    evaluator._load_dataset()
    rows = []
    matching = 0
    for i, result in enumerate(main_run):
        sample = evaluator.dataset[i]
        area, b2b, p2b, pins, flags = sample['input']
        n = int((area != -1).sum())
        assert n == 21 + i and reference[i]['test_id'] == i
        base, targets = evaluator._extract_baseline(i, sample['label'], b2b, p2b, pins, n)
        # Like the official interface, expose only prescribed geometry to search.
        known = torch.full((n, 4), -1.)
        for j in range(n):
            if flags[j, 1]:
                known[j] = torch.tensor(targets[j])
            elif flags[j, 0]:
                known[j, 2:] = torch.tensor(targets[j][2:])
        problem = ProblemInput.from_solve(n, area, b2b, p2b, pins, flags, known)

        def score(coords, variant, repeat=1, starts=0, stats=None):
            stats = stats or {}
            arr = np.asarray(coords)
            assert arr.shape == (n, 4) and np.isfinite(arr).all() and np.min(arr[:, :2]) >= 0.
            m = evaluate_solution(dict(positions=arr.tolist(), runtime=1.), base, flags,
                                  b2b, p2b, pins, area, targets, median_runtime=1.)
            rows.append(dict(test_id=i, blocks=n, variant=variant, repeat=repeat, cost=m.cost,
                             feasible=int(m.is_feasible), boundary=m.boundary_violations,
                             grouping=m.grouping_violations, mib=m.mib_violations, starts=starts,
                             actions=stats.get('actions', 0), trials=stats.get('trials', 0),
                             accepted=int(stats.get('accepted', False))))
            return m.cost

        assert len(result) == 9
        for name, data in result.items():
            cost = score(data['layout'], name, starts=data['starts'])
            if name == 'control':
                assert math.isclose(cost, reference[i]['cost'], abs_tol=1e-9)
                matching += int(np.array_equal(data['layout'], profiles[0][i]['legal']))
        for r, traces in enumerate(profiles, 1):
            prior = traces[i]
            assert prior['n'] == n
            x = np.array(prior['parent'])
            score(x, 'parent', r)
            for name in ('ecbl', 'block', 'strips'):
                child, stats = x, {}
                if prior['q']:
                    hosts = None if name == 'ecbl' else slots(x, name == 'strips')
                    child, stats = refine(problem, x, policy=None, budget=12, slots=hosts)
                if name == 'ecbl':
                    assert np.array_equal(child, prior['ordered']), (i, r)
                    for key in ['actions', 'trials', 'accepted']:
                        assert prior['rule'].get(key) == stats.get(key)
                assert stats.get('trials', 0) <= 12
                score(child, name, r, stats=stats)
    assert len(rows) == 2100
    result_file = path/'modules.csv'
    with result_file.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    audit.update(control_matches_prior=matching, ecbl_exact_replays=300, csv_sha256=sha(result_file),
                 replay_sha256=sha(Path(__file__)), trace_sha256=sha(raw), parents_sha256=list(map(sha, parents)))
    write(path/'modules.json', audit)
    print(audit)


if __name__ == '__main__':
    main()
