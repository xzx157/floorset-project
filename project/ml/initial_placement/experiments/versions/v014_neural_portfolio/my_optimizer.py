"""Official stage-one entry point for the constraint Transformer."""

import os
from pathlib import Path

import torch

from iccad2026_evaluate import FloorplanOptimizer

VERSION = Path(__file__).resolve().parent
CHECKPOINT = VERSION / 'checkpoints/model.pt'
if not __package__:
    __package__ = f'project.ml.initial_placement.experiments.versions.{VERSION.name}'

from .input import encode, collate
from .model import PlacementTransformer
from .output import decode
from .legalize import legalize
from .continuous import warmup
from .scanline import warmup as warmup_scanline
from .polish import polish
from .neighborhood import refine
from .neural_candidates import propose_neural
import time


class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        requested = os.environ.get('FLOORSET_DEVICE', 'cpu')
        self.device = torch.device(requested)
        checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
        self.model = PlacementTransformer(checkpoint['config']).to(self.device)
        self.model.load_state_dict(checkpoint['model'])
        self.model.eval()
        warmup()
        warmup_scanline()
        self.last_diagnostics = None
        self.device_name = torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else 'CPU'
        if self.verbose:
            print(f'Transformer device: {self.device}; hardware: {self.device_name}')

    @torch.inference_mode()
    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity, pins_pos, constraints, target_positions=None):
        if block_count == 0:
            return []
        areas, flags = area_targets[:block_count].cpu(), constraints[:block_count].cpu()
        rigid = (flags[:, :2] > 0).any(-1)
        if target_positions is None and rigid.any():
            raise ValueError('Fixed/preplaced modules require target_positions')
        known = target_positions[:block_count].cpu() if target_positions is not None else areas.new_full((block_count, 4), -1)
        sample = encode(areas, b2b_connectivity, p2b_connectivity, pins_pos, flags, known)
        batch = {key: value.to(self.device) for key, value in collate([sample]).items()}
        # Float32 geometry is retained through inference and sparse projection.
        prediction = self.model(batch)
        rectangles = decode(prediction, batch)[0].cpu().numpy() * float(sample['scale'])
        result, diagnostics = legalize(rectangles, areas.numpy(), flags.numpy(), known.numpy(),
                                       prediction['directions'][0].cpu().numpy(), prediction['contacts'][0].cpu().numpy(),
                                       b2b_connectivity.cpu().numpy(), p2b_connectivity.cpu().numpy(), pins_pos.cpu().numpy())
        diagnostics['mib_input_conflicts'] = sample['mib_conflicts']
        result,diagnostics['guarded_polish']=polish(result,areas.numpy(),flags.numpy(),known.numpy(),
                b2b_connectivity.cpu().numpy(),p2b_connectivity.cpu().numpy(),pins_pos.cpu().numpy(),.0008*block_count)
        quality_started = time.perf_counter()
        result, diagnostics['neural_candidates'] = propose_neural(rectangles, result, areas.numpy(), flags.numpy(), known.numpy(),
                prediction['directions'][0].cpu().numpy(), prediction['contacts'][0].cpu().numpy(),
                b2b_connectivity.cpu().numpy(), p2b_connectivity.cpu().numpy(), pins_pos.cpu().numpy(), .003*block_count)
        result, diagnostics['shape_neighborhood'] = refine(result, areas.numpy(), flags.numpy(), known.numpy(),
                b2b_connectivity.cpu().numpy(), p2b_connectivity.cpu().numpy(), pins_pos.cpu().numpy(), max(0., .012*block_count-(time.perf_counter()-quality_started)))
        diagnostics['device'] = str(self.device)
        self.last_diagnostics = diagnostics
        if self.verbose:
            print(f'Transformer placement: {diagnostics}')
        return result
