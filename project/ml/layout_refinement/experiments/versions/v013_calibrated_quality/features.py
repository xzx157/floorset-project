"""Input-only reference features and observations available before sizing."""

import numpy as np


REFERENCE_FEATURES = (
    "log_count", "edge_density", "pin_edges_per_block", "pin_weight_fraction",
    "block_weight_cv", "pin_weight_cv", "degree_cv", "max_degree_fraction",
    "area_cv", "area_q10", "area_q50", "area_q90", "largest_area_fraction",
    "pin_span_x", "pin_span_y", "pin_max_x", "pin_max_y", "pin_center_x", "pin_center_y",
    "rigid_fraction", "preplaced_fraction", "known_width", "known_height", "known_aspect_mean",
    "boundary_fraction", "boundary_left", "boundary_right", "boundary_top", "boundary_bottom",
    "grouped_fraction", "group_count_per_block", "largest_group_fraction",
    "mib_fraction", "mib_count_per_block", "largest_mib_fraction",
    "log_edge_weight_per_block", "log_pin_count",
)
POST_FEATURES = REFERENCE_FEATURES + (
    "raw_log_wire", "raw_log_area", "raw_width", "raw_height", "raw_log_cost",
    "raw_boundary_rel", "raw_grouping_rel", "raw_mib_rel", "raw_soft_rel",
    "initial_log_wire", "initial_log_area", "initial_soft_rel", "initial_log_cost",
    "raw_initial_log_wire", "raw_initial_log_area", "raw_initial_soft_delta",
    "aspect_abs_mean", "aspect_abs_max", "free_aspect_abs_mean",
    "active_empty_per_block", "top_directions_fraction", "covered_mean", "covered_max", "depth",
)


def _cv(values):
    return float(np.std(values) / max(np.mean(values), 1e-12)) if len(values) else 0.


def reference_features(problem):
    n, areas, flags = problem.block_count, problem.area_targets, problem.constraints
    if n == 0:
        return np.zeros(len(REFERENCE_FEATURES))
    scale = np.sqrt(areas.sum())
    b2b, p2b = problem.b2b_connectivity, problem.p2b_connectivity
    bw, pw = float(b2b[:, 2].sum()), float(p2b[:, 2].sum())
    degrees = np.zeros(n)
    np.add.at(degrees, b2b[:, 0].astype(int), b2b[:, 2])
    np.add.at(degrees, b2b[:, 1].astype(int), b2b[:, 2])
    pins = problem.pins_pos[~(problem.pins_pos == -1).all(axis=1)] / scale
    span = np.ptp(pins, axis=0) if len(pins) else np.zeros(2)
    maxima = pins.max(axis=0) if len(pins) else np.zeros(2)
    center = pins.mean(axis=0) if len(pins) else np.zeros(2)
    rigid = flags[:, :2].any(axis=1)
    dimensions = problem.target_positions[rigid, 2:] / scale
    known_extent = dimensions.max(axis=0) if len(dimensions) else np.zeros(2)
    known_aspect = float(np.abs(np.log(dimensions[:, 0] / dimensions[:, 1])).mean()) if len(dimensions) else 0.
    group_features = []
    for column in (3, 2):
        _, counts = np.unique(flags[flags[:, column] > 0, column], return_counts=True)
        group_features.extend((counts.sum() / n, len(counts) / n, counts.max(initial=0) / n))
    values = np.array([
        np.log(n), len(b2b) / max(1, n * (n - 1)), len(p2b) / n, pw / max(bw + pw, 1e-12),
        _cv(b2b[:, 2]), _cv(p2b[:, 2]), _cv(degrees), degrees.max(initial=0) / max(degrees.sum(), 1e-12),
        _cv(areas), *np.quantile(areas / areas.mean(), [.1, .5, .9]), areas.max() / areas.sum(),
        *span, *maxima, *center, rigid.mean(), flags[:, 1].mean(), *known_extent, known_aspect,
        (flags[:, 4] != 0).mean(), *[(flags[:, 4] & bit != 0).mean() for bit in (1, 2, 4, 8)],
        *group_features, np.log1p((bw + pw) / n), np.log1p(len(pins)),
    ], dtype=float)
    if values.shape != (len(REFERENCE_FEATURES),) or not np.isfinite(values).all():
        raise ValueError("nonfinite or mismatched reference observations")
    return values


def post_features(problem, node, initial_metrics, objective, input_features=None):
    """No candidate sizing result, labels or reference metrics are accepted."""
    base = reference_features(problem) if input_features is None else input_features
    raw = node.raw
    wire, area = objective.wire(raw), float(np.prod(np.ptp(np.r_[raw[:, :2], raw[:, :2] + raw[:, 2:]], axis=0)))
    snapshot = node.snapshot
    b, g, m, soft = snapshot.features[9:13]
    initial_wire, initial_area, initial_soft = initial_metrics
    raw_cost = objective.from_metrics(wire, area, soft)
    initial_cost = objective.from_metrics(initial_wire, initial_area, initial_soft)
    extent = (raw[:, :2] + raw[:, 2:]).max(axis=0) - raw[:, :2].min(axis=0)
    aspect = np.abs(np.log(raw[:, 2] / raw[:, 3]))
    free = ~problem.constraints[:, :2].any(axis=1)
    topology = node.topology
    log = lambda x: float(np.log(max(float(x), 1e-12)))
    extra = [
        log(wire / objective.wire_reference), log(area / objective.area_reference),
        *(extent / objective.scale), log(raw_cost), b, g, m, soft,
        log(initial_wire / objective.wire_reference), log(initial_area / objective.area_reference),
        initial_soft, log(initial_cost), log((wire + 1e-9) / (initial_wire + 1e-9)),
        log(area / max(initial_area, 1e-12)), soft - initial_soft,
        aspect.mean(), aspect.max(), aspect[free].mean() if free.any() else 0.,
        topology.active_count / problem.block_count - 1,
        np.mean(topology.direction), np.mean(topology.cover) / max(1, topology.active_count),
        max(topology.cover) / max(1, topology.active_count), node.depth / 64,
    ]
    values = np.r_[base, extra]
    if values.shape != (len(POST_FEATURES),) or not np.isfinite(values).all():
        raise ValueError("nonfinite or mismatched pre-sizing observations")
    return values
