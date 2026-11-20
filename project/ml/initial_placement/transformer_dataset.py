"""Original shard loading with disjoint shard-level internal validation."""

import hashlib
from importlib import import_module
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

VERSION_PACKAGE = 'project.ml.initial_placement.experiments.versions.v003_transformer'


class LayoutDataset(Dataset):
    def __init__(self, root, split, limit=None, package=VERSION_PACKAGE):
        root = Path(root)
        self.manifest = json.loads((root / 'manifest.json').read_text())
        self.shards = []
        self.indices = []
        self.records = []
        by_scale = {}
        for record in self.manifest['shards']:
            by_scale.setdefault(record['blocks'], []).append(record)
        for n, records in sorted(by_scale.items()):
            if len(records) < 2:
                continue
            records = sorted(records, key=lambda r: r['sha256'])
            selected = records[-1:] if split == 'validation' else records[:-1]
            for record in selected:
                path = root / record['path']
                if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
                    raise ValueError(f'Shard fingerprint changed: {path}')
                shard = torch.load(path, map_location='cpu', weights_only=True)
                if len(shard) != 7:
                    raise ValueError(f'Expected seven original fields: {path}')
                index = len(self.shards)
                self.shards.append(shard)
                self.records.append(record)
                self.indices.extend((index, i) for i in range(len(shard[0])))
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
        known = torch.full_like(target, -1)
        anchored = flags[:, 1] > 0
        rigid = (flags[:, :2] > 0).any(-1)
        known[anchored, :2] = target[anchored, :2]
        known[rigid, 2:] = target[rigid, 2:]
        result = self.encode(areas, shard[1][layout], shard[2][layout], shard[3][layout], flags, known)
        result['target'] = target / result['scale']
        return result
