"""Constraint tokens and permutation-equivariant pair relationships."""

import torch

FEATURE_DIM = 24
RELATION_DIM = 5


def encode(areas, b2b, p2b, pins, flags, known):
    areas, b2b, p2b, pins, flags, known = [x.detach().cpu().float() for x in
                                         (areas, b2b, p2b, pins, flags, known)]
    n = len(areas)
    if n == 0 or not torch.isfinite(areas).all() or (areas <= 0).any():
        raise ValueError("Positive finite module areas are required")
    pin_valid = ~(pins == -1).all(-1)
    pin_map = torch.full((len(pins),), -1, dtype=torch.long)
    pin_map[pin_valid] = torch.arange(int(pin_valid.sum()))
    pin_edges = p2b[(p2b[:, 0] >= 0) & (p2b[:, 0] < len(pins))].clone()
    pin_edges[:, 0] = pin_map[pin_edges[:, 0].long()]
    pins = pins[pin_valid]
    scale = areas.sum().sqrt()
    anchored = flags[:, 1] > 0
    rigid = (flags[:, :2] > 0).any(-1)
    if (known[rigid, 2:] <= 0).any():
        raise ValueError("Fixed/preplaced geometry is required")
    permitted = torch.zeros_like(known)
    permitted[anchored, :2] = known[anchored, :2] / scale
    permitted[rigid, 2:] = known[rigid, 2:] / scale
    groups = [(column, value, torch.where(flags[:, column] == value)[0])
              for column in (2, 3) for value in flags[:, column].unique().tolist() if value > 0]
    p = len(pins)
    total = n + p + len(groups) + 1
    features = torch.zeros(total, FEATURE_DIM)
    kinds = torch.zeros(total, dtype=torch.long)
    relations = torch.zeros(total, total, RELATION_DIM)
    features[:n, 0] = areas.sqrt() / scale
    features[:n, 1] = torch.log(areas / areas.sum()).clamp_min(-20)
    features[:n, 2:4] = flags[:, :2] > 0
    features[:n, 4:8] = (flags[:, 4:5].long() & torch.tensor([1, 2, 4, 8])) != 0
    features[:n, 8:12] = permitted
    features[n:n+p, 8:10] = pins / scale
    kinds[n:n+p] = 1
    block_weights = torch.zeros(n, n)
    edges = b2b[(b2b[:, :2] >= 0).all(-1) & (b2b[:, :2] < n).all(-1)]
    source, target = edges[:, 0].long(), edges[:, 1].long()
    weights = edges[:, 2].clamp_min(0)
    block_weights.index_put_((source, target), weights, accumulate=True)
    block_weights.index_put_((target, source), weights, accumulate=True)
    relations[:n, :n, 0] = block_weights / block_weights.max().clamp_min(1e-9)
    degree = block_weights.sum(-1)
    features[:n, 15] = degree / degree.sum().clamp_min(1e-9)
    pin_weights = torch.zeros(n, p)
    edges = pin_edges[(pin_edges[:, 0] >= 0) & (pin_edges[:, 0] < p) & (pin_edges[:, 1] >= 0) & (pin_edges[:, 1] < n)]
    pin_weights.index_put_((edges[:, 1].long(), edges[:, 0].long()), edges[:, 2].clamp_min(0), accumulate=True)
    pin_degree = pin_weights.sum(-1, keepdim=True)
    features[:n, 12:14] = pin_weights @ (pins / scale) / pin_degree.clamp_min(1e-9)
    features[:n, 14] = (pin_degree[:, 0] > 0).float()
    pin_scale = pin_weights.max().clamp_min(1e-9) if p else areas.new_tensor(1.0)
    relations[:n, n:n+p, 0] = pin_weights / pin_scale
    relations[n:n+p, :n, 0] = relations[:n, n:n+p, 0].T
    shape_source = torch.arange(n)
    shape_area = areas.clone()
    prescribed = torch.full((n, 2), -1.0)
    prescribed[rigid] = known[rigid, 2:]
    mib_conflicts = 0
    for offset, (column, _, members) in enumerate(groups):
        token = n + p + offset
        kinds[token] = 2 if column == 2 else 3
        features[token] = features[members].mean(0)
        features[token, 20] = len(members) / n
        relations[members, token, 3] = 1
        relations[token, members, 3] = 1
        relation_column = 1 if column == 2 else 2
        relations[members[:, None], members[None, :], relation_column] = 1
        features[members, 16 + column - 2] = len(members) / n
        if column != 2:
            continue
        free = members[~rigid[members]]
        fixed = members[rigid[members]]
        lower = (areas[free] * 0.9901).max() if len(free) else torch.tensor(0.)
        upper = (areas[free] * 1.0099).min() if len(free) else torch.tensor(float('inf'))
        compatible = lower <= upper
        if len(fixed):
            dimensions = known[fixed[0], 2:]
            compatible = compatible and torch.allclose(known[fixed, 2:], dimensions.expand(len(fixed), 2), atol=1e-5, rtol=0)
            common_area = dimensions.prod()
            compatible = compatible and lower <= common_area <= upper
            if compatible:
                prescribed[members] = dimensions
        elif compatible:
            shape_area[members] = areas[members].mean().clamp(lower, upper)
            shape_source[members] = token
        if not compatible:
            mib_conflicts += 1
    kinds[-1] = 4
    features[-1] = features[:n].mean(0)
    features[-1, 20] = n / 120
    features[-1, 21] = p / 256
    relations[-1, :, 4] = 1
    relations[:, -1, 4] = 1
    return dict(features=features, kinds=kinds, relations=relations, scale=scale,
                areas=areas / scale.square(), flags=flags, known=known / scale,
                shape_area=shape_area / scale.square(), shape_source=shape_source,
                prescribed=prescribed / scale, block_weights=block_weights,
                pin_weights=pin_weights, pins=pins / scale, n=n, mib_conflicts=mib_conflicts)


def collate(samples):
    batch, tokens, blocks = len(samples), max(len(s['features']) for s in samples), max(s['n'] for s in samples)
    pins = max(len(s['pins']) for s in samples)
    result = dict(features=torch.zeros(batch, tokens, FEATURE_DIM), kinds=torch.zeros(batch, tokens, dtype=torch.long),
                  relations=torch.zeros(batch, tokens, tokens, RELATION_DIM), padding=torch.ones(batch, tokens, dtype=torch.bool),
                  valid=torch.zeros(batch, blocks, dtype=torch.bool), pins=torch.zeros(batch, pins, 2),
                  pin_weights=torch.zeros(batch, blocks, pins), block_weights=torch.zeros(batch, blocks, blocks))
    for name, size in [('areas', ()), ('shape_area', ()), ('shape_source', ()), ('flags', (5,)),
                       ('known', (4,)), ('prescribed', (2,)), ('target', (4,))]:
        dtype = torch.long if name == 'shape_source' else torch.float32
        result[name] = torch.zeros((batch, blocks, *size), dtype=dtype)
    for i, sample in enumerate(samples):
        n, t, p = sample['n'], len(sample['features']), len(sample['pins'])
        for name in ('features', 'kinds'):
            result[name][i, :t] = sample[name]
        result['relations'][i, :t, :t] = sample['relations']
        result['padding'][i, :t] = False
        result['valid'][i, :n] = True
        for name in ('areas', 'shape_area', 'shape_source', 'flags', 'known', 'prescribed', 'target'):
            if name in sample:
                result[name][i, :n] = sample[name]
        result['pins'][i, :p] = sample['pins']
        result['pin_weights'][i, :n, :p] = sample['pin_weights']
        result['block_weights'][i, :n, :n] = sample['block_weights']
    return result
