"""Constraint encoding, geometry and relation Transformer integration checks."""

from importlib import import_module
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PACKAGE = 'project.ml.initial_placement.experiments.versions.v020_refined_reference'
inputs = import_module('.input', PACKAGE)
output = import_module('.output', PACKAGE)
losses = import_module('.loss', PACKAGE)
model_class = import_module('.model', PACKAGE).PlacementTransformer
legal = import_module('.legalize', PACKAGE)


class TransformerTests(unittest.TestCase):
    def sample(self):
        areas = torch.tensor([4., 4., 9.])
        flags = torch.tensor([[0., 0., 1., 1., 1.], [0., 0., 1., 1., 0.], [1., 1., 0., 0., 0.]])
        known = torch.tensor([[-1., -1., -1., -1.], [-1., -1., -1., -1.], [-3., 2., 3., 3.]])
        return inputs.encode(areas, torch.tensor([[0., 1., 1.]]), torch.tensor([[0., 0., 1.]]),
                             torch.tensor([[0., 0.]]), flags, known)

    def test_shared_mib_shape_and_immutable_preplacement(self):
        sample = self.sample()
        batch = inputs.collate([sample])
        prediction = dict(centers=torch.randn(1, 3, 2), log_ratios=torch.randn(1, len(sample['features'])))
        rectangles = output.decode(prediction, batch)[0]
        self.assertTrue(torch.equal(rectangles[0, 2:], rectangles[1, 2:]))
        self.assertTrue(torch.allclose(rectangles[:2, 2:].prod(-1), sample['areas'][:2]))
        self.assertTrue(torch.allclose(rectangles[2], sample['known'][2]))

    def test_unpermitted_reference_geometry_cannot_enter_features(self):
        sample = self.sample()
        self.assertTrue(torch.equal(sample['features'][:2, 8:12], torch.zeros(2, 4)))

    def test_module_permutation_preserves_predicted_geometry(self):
        torch.manual_seed(4)
        model = model_class(dict(width=32, heads=4, encoder_layers=1, decoder_layers=1, feedforward=64)).eval()
        original = self.sample()
        permutation = torch.tensor([2, 0, 1])
        inverse = torch.argsort(permutation)
        areas = original['areas'] * original['scale'].square()
        known = original['known'] * original['scale']
        shuffled = inputs.encode(areas[permutation], torch.tensor([[1., 2., 1.]]),
                                 torch.tensor([[0., 1., 1.]]), torch.tensor([[0., 0.]]),
                                 original['flags'][permutation], known[permutation])
        with torch.inference_mode():
            first_batch, second_batch = inputs.collate([original]), inputs.collate([shuffled])
            first = output.decode(model(first_batch), first_batch)[0]
            second = output.decode(model(second_batch), second_batch)[0][inverse]
        self.assertTrue(torch.allclose(first, second, atol=1e-6))

    def test_incompatible_mib_areas_keep_hard_area_constraints(self):
        areas = torch.tensor([4., 9.])
        flags = torch.tensor([[0., 0., 1., 0., 0.], [0., 0., 1., 0., 0.]])
        sample = inputs.encode(areas, torch.empty(0, 3), torch.empty(0, 3), torch.empty(0, 2),
                               flags, torch.full((2, 4), -1.))
        batch = inputs.collate([sample])
        predicted = dict(centers=torch.zeros(1, 2, 2), log_ratios=torch.zeros(1, len(sample['features'])))
        rectangles = output.decode(predicted, batch)[0]
        self.assertTrue(torch.allclose(rectangles[:, 2:].prod(-1), sample['areas']))
        self.assertEqual(sample['mib_conflicts'], 1)

    def test_padding_does_not_change_real_module_predictions(self):
        torch.manual_seed(3)
        model = model_class(dict(width=32, heads=4, encoder_layers=1, decoder_layers=1, feedforward=64)).eval()
        sample = self.sample()
        single = inputs.collate([sample])
        padded = {key: value.clone() for key, value in single.items()}
        t = len(sample['features'])
        padded['features'] = torch.cat((single['features'], torch.randn(1, 2, inputs.FEATURE_DIM)), 1)
        padded['kinds'] = torch.cat((single['kinds'], torch.zeros(1, 2, dtype=torch.long)), 1)
        padded['padding'] = torch.cat((single['padding'], torch.ones(1, 2, dtype=torch.bool)), 1)
        padded['relations'] = torch.zeros(1, t+2, t+2, inputs.RELATION_DIM)
        padded['relations'][:, :t, :t] = single['relations']
        with torch.inference_mode():
            left, right = model(single), model(padded)
        self.assertTrue(torch.allclose(left['centers'], right['centers'], atol=1e-6))

    def test_full_loss_has_finite_backward_gradients(self):
        model = model_class(dict(width=32, heads=4, encoder_layers=1, decoder_layers=1, feedforward=64))
        sample = self.sample()
        sample['target'] = torch.tensor([[0., 0., 2., 2.], [2., 0., 2., 2.], [-3., 2., 3., 3.]]) / sample['scale']
        batch = inputs.collate([sample])
        value, _ = losses.objective(model(batch), batch, 1.0)
        value.backward()
        self.assertTrue(torch.isfinite(value))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))


if __name__=='__main__':unittest.main()
