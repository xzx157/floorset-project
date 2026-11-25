"""Original shard loading with disjoint shard-level internal validation."""

import hashlib
from functools import lru_cache
from importlib import import_module
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

VERSION_PACKAGE = 'project.ml.initial_placement.experiments.versions.v020_refined_reference'


def allowed_geometry(target,flags):
    """Mask original geometry without a float32 normalize/denormalize round trip."""
    known=torch.full_like(target,-1)
    anchored=flags[:,1]>0
    rigid=(flags[:,:2]>0).any(-1)
    known[rigid,2:]=target[rigid,2:]
    known[anchored]=target[anchored]
    return known


def _read_shard(root, record):
    path = root / record['path']
    if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError(f'Shard fingerprint changed: {path}')
    shard = torch.load(path, map_location='cpu', weights_only=True)
    if len(shard) != 7:
        raise ValueError(f'Expected seven original fields: {path}')
    return shard


class _LazyShards:
    def __init__(self, root, records):
        self.records = records

        @lru_cache(maxsize=4)
        def load(index):
            record = records[index]
            shard = _read_shard(root, record)
            if len(shard[0]) != record.get('samples', len(shard[0])):
                raise ValueError(f'Shard sample count changed: {record["path"]}')
            return shard

        self._load = load

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self._load(index)


class LayoutDataset(Dataset):
    def __init__(self, root, split, limit=None, package=VERSION_PACKAGE, *, preload=True):
        if split not in ('training', 'validation'):
            raise ValueError('split must be training or validation')
        root = Path(root)
        self.manifest = json.loads((root / 'manifest.json').read_text())
        audit_path = root / 'split_audit.json'
        if not audit_path.is_file():
            raise ValueError('Run project/scripts/audit_data_split.py --output <data>/split_audit.json before training or internal validation')
        audit = json.loads(audit_path.read_text(encoding='utf-8'))
        self.split_audit_sha256 = hashlib.sha256(audit_path.read_bytes()).hexdigest()
        self.clean_internal_validation_layouts = audit.get('clean_internal_validation_layouts')
        if hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest() != audit['dataset_manifest_sha256']:
            raise ValueError('Dataset manifest changed since the split audit; repeat the audit')
        if audit['public_area_matches'] or audit['public_geometry_matches']:
            raise ValueError('Potential public validation overlap found; review before training')
        excluded = {(r['shard'], r['index']) for r in audit['exclude_from_internal_validation']}
        self.excluded_validation_layouts = len(excluded)
        self.indices = []
        self.records = []
        self.shards = [] if preload else _LazyShards(root, self.records)
        by_scale = {}
        for record in self.manifest['shards']:
            by_scale.setdefault(record['blocks'], []).append(record)
        for n, records in sorted(by_scale.items()):
            if len(records) < 2:
                continue
            records = sorted(records, key=lambda r: r['sha256'])
            selected = records[-1:] if split == 'validation' else records[:-1]
            for record in selected:
                samples = record.get('samples')
                if preload or samples is None:
                    shard = _read_shard(root, record)
                    samples = len(shard[0])
                    if preload:
                        self.shards.append(shard)
                index = len(self.records)
                self.records.append(record)
                self.indices.extend((index, i) for i in range(samples)
                                    if split != 'validation' or (record['path'], i) not in excluded)
        if limit and len(self.indices) > limit:
            generator = torch.Generator().manual_seed(20261121)
            selected = torch.randperm(len(self.indices), generator=generator)[:limit].tolist()
            self.indices = [self.indices[i] for i in selected]
        if not self.indices:
            raise ValueError('No layouts available for the requested split')
        self.encode = import_module('.input', package).encode

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        shard_id, layout = self.indices[index]
        shard = self.shards[shard_id]
        block = shard[0][layout]
        valid = block[:, 0] > 0
        areas, flags = block[valid, 0], block[valid, 1:]
        target = shard[5][layout][valid][:, [2, 3, 0, 1]].float()
        known = allowed_geometry(target,flags)
        result = self.encode(areas, shard[1][layout], shard[2][layout], shard[3][layout], flags, known)
        result['target'] = target / result['scale']
        return result
