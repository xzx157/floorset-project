"""Replace only the learned prediction bundle, using solve inputs alone."""
import math

import numpy as np
import torch

from project.ml.initial_placement.experiments.versions.v160_ecbl_room_q import my_optimizer as frozen


def quadratic_seed(batch):
    def array(key):
        return batch[key][0].cpu().numpy().astype(np.float64)

    edges, pins = array("block_weights"), array("pin_weights")
    n = len(edges)
    k = math.ceil(math.sqrt(n))
    ids = np.arange(n)
    grid = (np.column_stack((ids % k, ids // k)) + 0.5) / k
    degree = edges.sum(1) + pins.sum(1)
    ridge = max(1e-8, 0.1 * degree.mean())
    system = np.diag(degree + ridge) - edges
    rhs = pins @ array("pins") + ridge * grid
    fixed = array("flags")[:, 1] > 0
    known = array("known")[fixed]
    system[fixed] = np.eye(n)[fixed]
    rhs[fixed] = known[:, :2] + known[:, 2:] / 2
    centers = np.linalg.solve(system, rhs)
    ref = batch["features"]
    return dict(centers=torch.as_tensor(centers[None], device=ref.device, dtype=ref.dtype),
                log_ratios=ref.new_zeros(ref.shape[:2]),
                directions=ref.new_zeros((1, n, n, 4)),
                contacts=ref.new_zeros((1, n, n)))


class MyOptimizer(frozen.MyOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        self.legalizer.model = quadratic_seed
