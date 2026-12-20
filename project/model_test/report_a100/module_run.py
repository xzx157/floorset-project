"""Run the single-card controls and masks via the repository's official test harness."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from run import ENV, HERE, ROOT, VERSIONS, GPU, freeze, observe, sample, sha, write


def main():
    os.umask(0o077)
    directory = HERE / 'runs' / sys.argv[1]
    assert directory.parent == HERE / 'runs' and directory.name not in ('.', '..')
    directory.mkdir(parents=True)
    version = VERSIONS / 'report_modules'
    entry = version / 'my_optimizer.py'
    assert not sample()['foreign']
    hashes = freeze()
    before = json.loads((HERE / 'runs/report01/config.json').read_text())['sha256']
    assert not [key for key, digest in before.items() if key in hashes and hashes[key] != digest
                and not key.startswith('project/scripts/')]
    config = dict(gpu=GPU, seed=20261011, threads=2, entry_sha256=sha(entry),
                  launcher_sha256=sha(Path(__file__)), matched=sum(before.get(k) == v for k,v in hashes.items()))
    write(directory/'inputs.json', hashes)
    stop, log = threading.Event(), []
    observer = threading.Thread(target=observe, args=(stop, log), daemon=True)
    observer.start()
    try:
        for phase, ids in [('smoke', [0, 49, 99]), ('full', list(range(100)))]:
            print('START', phase, flush=True)
            out = directory / phase
            out.mkdir()
            params = ['--case-ids', *map(str, ids)] if phase == 'smoke' else ['--all']
            cmd = [sys.executable, '-B', 'project/scripts/test_optimizer.py', '--optimizer', str(entry),
                   *params, '--threads', '2', '--seed', '20261011', '--no-snapshot', '--require-feasible',
                   '--export-dir', str(out/'run')]
            with (out/'run.log').open('w') as f:
                subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True,
                               env=dict(ENV, FLOORSET_TRACE=str(out/'trace.jsonl')))
            report = json.loads((out/'run/summary.json').read_text())
            assert [c['test_id'] for c in report['cases']] == ids
            assert all(c['is_feasible'] and c['rescore_consistent'] for c in report['cases'])
            print('DONE', phase, flush=True)
        assert hashes == freeze()
    finally:
        stop.set()
        observer.join()
        write(directory/'monitor.json', log)
    assert log and not any(x.get('foreign') or x.get('error') for x in log)
    write(directory/'ok.json', config | dict(samples=len(log), foreign=0, hashes_rechecked=True))


if __name__ == '__main__':
    main()
