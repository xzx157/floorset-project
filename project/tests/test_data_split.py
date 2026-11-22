"""Enforce audited geometry-disjoint internal validation and manifest binding."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from project.ml.initial_placement import transformer_dataset
from project.ml.initial_placement.transformer_dataset import LayoutDataset

ROOT = Path(__file__).resolve().parents[2]


class DataSplitTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='.tmp-data-split-',dir=ROOT/'project')
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        records = []
        for index in range(2):
            block = torch.zeros(2,2,6)
            block[:,:,0] = 1.
            fp = torch.tensor([[[1.,1.,0.,0.],[1.,1.,1.,0.]],
                               [[1.,1.,2.,0.],[1.,1.,3.,0.]]])+index*.01
            fields = [block,torch.empty(2,0,3),torch.empty(2,0,3),torch.empty(2,0,2),
                      torch.empty(2,0),fp,torch.zeros(2,8)]
            path = self.root/f'{index}.th'
            torch.save(fields,path)
            records.append(dict(path=path.name,blocks=2,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        self.validation_path = max(records,key=lambda r:r['sha256'])['path']
        manifest = self.root/'manifest.json'
        manifest.write_text(json.dumps(dict(shards=records)),encoding='utf-8')
        self.audit = dict(dataset_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                          public_area_matches=0,public_geometry_matches=0,
                          exclude_from_internal_validation=[dict(shard=self.validation_path,index=0)])
        self.write_audit()

    def write_audit(self):
        (self.root/'split_audit.json').write_text(json.dumps(self.audit),encoding='utf-8')

    def test_excluded_geometry_cannot_enter_internal_validation(self):
        training = LayoutDataset(self.root,'training')
        validation = LayoutDataset(self.root,'validation')
        self.assertEqual(len(training),2)
        self.assertEqual(len(validation),1)
        self.assertEqual(validation.indices[0][1],1)
        self.assertEqual(validation.records[0]['path'],self.validation_path)

    def test_changed_manifest_and_public_overlap_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'split must'):
            LayoutDataset(self.root,'val')
        self.audit['public_geometry_matches'] = 1
        self.write_audit()
        with self.assertRaisesRegex(ValueError,'public validation overlap'):
            LayoutDataset(self.root,'training')
        self.audit['public_geometry_matches'] = 0
        self.audit['dataset_manifest_sha256'] = 'stale'
        self.write_audit()
        with self.assertRaisesRegex(ValueError,'manifest changed'):
            LayoutDataset(self.root,'validation')

    def test_lazy_shards_use_same_split_and_load_on_demand(self):
        manifest_path = self.root / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        for record in manifest['shards']:
            record['samples'] = 2
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        self.audit['dataset_manifest_sha256'] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        self.write_audit()
        eager = LayoutDataset(self.root, 'validation')
        read_shard = transformer_dataset._read_shard
        with patch.object(transformer_dataset, '_read_shard', wraps=read_shard) as read:
            lazy = LayoutDataset(self.root, 'validation', preload=False)
            self.assertEqual(lazy.indices, eager.indices)
            self.assertEqual(lazy.records, eager.records)
            read.assert_not_called()
            torch.testing.assert_close(lazy.shards[0][5], eager.shards[0][5])
            torch.testing.assert_close(lazy.shards[0][0], eager.shards[0][0])
            read.assert_called_once()


if __name__=='__main__':
    unittest.main()
