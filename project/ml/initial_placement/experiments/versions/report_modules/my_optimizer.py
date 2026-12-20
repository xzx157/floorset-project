"""Private, untimed stage-one replays. Only the unchanged control is returned."""
import json
import os
from types import FunctionType, SimpleNamespace

import numpy as np
import torch

from project.ml.initial_placement.experiments.versions.v160_ecbl_room_q import my_optimizer as frozen


CHANNELS = ('wire', 'shape', 'contact_group', 'membership', 'global')


def local(fn, **changes):
    copy = FunctionType(fn.__code__, dict(fn.__globals__, **changes), fn.__name__,
                        fn.__defaults__, fn.__closure__)
    copy.__kwdefaults__ = fn.__kwdefaults__
    return copy


def ablations(legalizer, args):
    original = legalizer.solve.__wrapped__
    legalize = original.__globals__['legalize']
    env = legalize.__globals__
    optimize = env['optimize']
    driver = optimize.__globals__['minimize']
    iterations = optimize.__globals__['ITERATIONS']
    assert tuple(iterations) == (80, 120, 140)

    def one_pass(fun, x0, *, args, options, **kw):
        # Skip both warm-start calls, including any evaluation of their objectives.
        if args[-1] in (30., 300.):
            return SimpleNamespace(x=x0)
        assert args[-1] == 3000.
        return driver(fun, x0, args=args, options=dict(options, maxiter=sum(iterations)), **kw)

    def translate(current, areas, flags, known, index, groups, tree, directions,
                  quality, contact_hard, boundary_hard):
        # Use the same continuous placement. A scanline cannot impose tree equalities.
        if contact_hard or boundary_hard:
            return []
        out = env['greedy'](current, flags)
        assert np.array_equal(out[:, 2:], current[:, 2:])
        return [out]

    def no_contact(rectangles, flags, scores):
        return env['group_tree'](rectangles, flags, np.zeros_like(scores))

    def predict(batch):
        edges = batch['relations'].clone()
        edges[..., channel] = 0
        return legalizer.model(dict(batch, relations=edges))

    def record(output):
        return dict(layout=output.layout.tolist(), starts=output.diagnostics['starts'],
                    route=output.diagnostics['route'])

    rows = {'control': record(legalizer.solve(*args))}
    for channel, name in enumerate(CHANNELS):
        view = SimpleNamespace(model=predict, device=legalizer.device,
                               checkpoint_sha256=legalizer.checkpoint_sha256)
        rows[name] = record(original(view, *args))
    for name, changes in [
            ('mst', dict(group_tree=no_contact)),
            ('single', dict(optimize=local(optimize, minimize=one_pass))),
            ('scanline', dict(repair=translate))]:
        solve = local(original, legalize=local(legalize, **changes))
        rows[name] = record(solve(legalizer, *args))
    return rows


class MyOptimizer(frozen.MyOptimizer):
    @torch.inference_mode()
    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        assert torch.cuda.device_count() == 1 and 'A100' in torch.cuda.get_device_name(0)
        args = (block_count, area_targets, b2b_connectivity, p2b_connectivity,
                pins_pos, constraints, target_positions)
        rows = ablations(self.legalizer, args)
        with open(os.environ['FLOORSET_TRACE'], 'a', encoding='utf8') as f:
            print(json.dumps(rows, allow_nan=False), file=f)
        return list(map(tuple, rows['control']['layout']))
