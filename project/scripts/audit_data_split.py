"""Audit shard separation and exact public-layout duplication without any model."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'iccad2026contest')]
import numpy as np
import torch
from iccad2026_evaluate import ContestEvaluator


def digest(array, sort_rows=False):
    values = np.asarray(array, dtype='<f8')
    values[values == 0] = 0.  # Canonicalize signed zero.
    if sort_rows and len(values):
        values = values[np.lexsort(tuple(values[:, j] for j in reversed(range(values.shape[1]))))]
    return hashlib.sha256(np.asarray(values.shape, dtype='<i8').tobytes()+values.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT/'project'):
        parser.error('Choose a new output file inside project/')
    torch.set_num_threads(1)
    data = ROOT/'project/ml/initial_placement/data/transformer'
    manifest = json.loads((data/'manifest.json').read_text(encoding='utf-8'))
    scales = {}
    for record in manifest['shards']:
        scales.setdefault(record['blocks'], []).append(record)
    held_out = {sorted(records, key=lambda r:r['sha256'])[-1]['sha256'] for records in scales.values()}
    train = {r['sha256'] for r in manifest['shards']} - held_out
    assert not train & held_out
    evaluator = ContestEvaluator(str(ROOT), verbose=False)
    evaluator._load_dataset()
    public_areas, public_geometry = {}, {}
    for i in range(100):
        sample = evaluator.dataset[i]
        areas, b2b, p2b, pins, flags = sample['input']
        n = int((areas != -1).sum())
        _, rectangles = evaluator._extract_baseline(i, sample['label'], b2b, p2b, pins, n)
        public_areas[digest(areas[:n].numpy())] = i
        public_geometry[digest(rectangles, True)] = i
    matches = []
    internal_matches = []
    geometry_by_split = {'training': {}, 'internal_held_out': {}}
    held_out_locations = []
    counts = {'training': 0, 'internal_held_out': 0}
    for number, record in enumerate(manifest['shards'], 1):
        path = data/record['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256']
        shard = torch.load(path, map_location='cpu', weights_only=True)
        split = 'internal_held_out' if record['sha256'] in held_out else 'training'
        for index in range(len(shard[0])):
            block = shard[0][index]
            valid = block[:, 0] > 0
            area_hash = digest(block[valid, 0].numpy())
            geometry_hash = digest(shard[5][index][valid][:, [2, 3, 0, 1]].numpy(), True)
            other = 'training' if split == 'internal_held_out' else 'internal_held_out'
            location = dict(split=split, shard=record['path'], index=index)
            if split == 'internal_held_out':
                held_out_locations.append((geometry_hash, location))
            if geometry_hash in geometry_by_split[other]:
                internal_matches.append(dict(first=geometry_by_split[other][geometry_hash], second=location))
            geometry_by_split[split].setdefault(geometry_hash, location)
            if area_hash in public_areas or geometry_hash in public_geometry:
                matches.append(dict(split=split, shard=record['path'], index=index,
                    public_case_by_areas=public_areas.get(area_hash),
                    public_case_by_geometry=public_geometry.get(geometry_hash)))
            counts[split] += 1
        if number % 50 == 0:
            print(json.dumps(dict(shards_checked=number, split=split, layouts_checked=counts)), flush=True)
    overlap = set(geometry_by_split['training']) & set(geometry_by_split['internal_held_out'])
    exclusions = [location for signature, location in held_out_locations if signature in overlap]
    report = dict(training_shards=len(train), internal_held_out_shards=len(held_out),
                  dataset_manifest_sha256=hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest(),
                  audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  overlapping_shard_hashes=len(train & held_out), layouts_checked=counts,
                  public_cases=100, public_area_matches=sum(m['public_case_by_areas'] is not None for m in matches),
                  public_geometry_matches=sum(m['public_case_by_geometry'] is not None for m in matches),
                  potential_matches=matches,
                  exact_geometry_overlap_between_internal_splits=internal_matches,
                  exclude_from_internal_validation=exclusions,
                  clean_internal_validation_layouts=counts['internal_held_out']-len(exclusions),
                  exclusion_policy='Drop every held-out example whose sorted reference rectangle set also occurs in training; training unchanged.',
                  scope='Exact float64 canonical area vectors and sorted reference rectangle sets; this is an audit only, not a training or optimizer input.',
                  limitations='No approximate or geometric-isomorphism deduplication is claimed.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('AUDIT',json.dumps({k:v for k,v in report.items() if k not in (
        'potential_matches', 'exact_geometry_overlap_between_internal_splits',
        'exclude_from_internal_validation')}),flush=True)


if __name__ == '__main__':
    main()
