"""Publish internal evidence without rectangle coordinates or model inputs."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def render(evidence):
    """Keep each case together while retaining readable experiment metadata."""
    if 'rows' not in evidence:
        return json.dumps(evidence, indent=2) + '\n'
    header = {k:v for k,v in evidence.items() if k != 'rows'}
    rows = ',\n'.join('    ' + json.dumps(row, separators=(',', ':')) for row in evidence['rows'])
    return json.dumps(header, indent=2)[:-2] + ',\n  "rows": [\n' + rows + '\n  ]\n}\n'


def main():
    evidence = HERE / 'internal_evidence'
    evidence.mkdir(exist_ok=True)
    experiments = []
    for path in sorted((HERE / 'runs').glob('*.json')):
        original = json.loads(path.read_text())
        clean = dict(original)
        if 'versions' in clean and 'rows' in clean:
            clean['rows'] = [dict(row, results={
                version: {key: value for key, value in result.items() if key != 'layout'}
                for version, result in row['results'].items()}) for row in clean['rows']]
        clean['raw_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        clean['raw_server_path'] = str(path)
        clean['export_policy'] = 'Rectangles removed; all cases, timings, metrics and failures retained.'
        (evidence / path.name).write_text(render(clean))
        experiments.append(dict(file=path.name, raw_sha256=clean['raw_sha256'],
                                cases=len(original.get('rows', [])),
                                summary=original.get('summary'), versions=original.get('versions')))
    (HERE / 'INTERNAL_PROGRESS.json').write_text(json.dumps(dict(
        scope='Internal validation and synthetic network tests, never official public scores',
        experiments=experiments), indent=2) + '\n')


if __name__ == '__main__':
    main()
