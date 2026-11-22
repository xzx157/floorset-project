"""The cheap topology transition and its policy observation, shared by both modes."""

from dataclasses import dataclass

import numpy as np

from .ecbl import ECBL, Decoder, Incompatible
from ..v001_lp_geometry.objective import InputObjective


STATE_FEATURES = ("count", "width", "height", "area", "wire", "boundary_miss",
                  "anchored", "active_fb_per_block", "round_progress")
MOVE_FEATURES = STATE_FEATURES + tuple("delta_" + x for x in STATE_FEATURES[1:6]) + (
    "swap", "swap_fb", "turn", "grow", "shrink", "insertion_index", "room_area", "other_room_area",
    "same_group", "same_mib", "connection", "from_top", "covered_fraction", "delta_active_fb",
)


@dataclass(frozen=True)
class State:
    topology: ECBL
    decoder: Decoder
    raw: np.ndarray

    def __post_init__(self):
        self.raw.setflags(write=False)


class TopologyEnvironment:
    def __init__(self, problem, initial, extend_factor, topology=None):
        self.problem = problem
        self.objective = InputObjective(problem)
        self.sizes = initial[:, 2:].copy()
        rigid = problem.constraints[:, :2].any(axis=1)
        self.sizes[rigid] = problem.target_positions[rigid, 2:]
        self.sizes.setflags(write=False)
        self.connections = np.zeros((len(initial), len(initial)))
        for a, b, weight in problem.b2b_connectivity:
            i, j = int(a), int(b)
            self.connections[i, j] += weight
            self.connections[j, i] += weight
        self.connections /= max(1., self.connections.max(initial=0.))
        supplied = topology is not None
        if not supplied:
            topology = ECBL.from_layout(initial, extend_factor)
        elif isinstance(topology, dict) and topology.get("encoding") == "ecbl/v1":
            topology = ECBL.from_lists(topology["S"], topology["L"], topology["T"])
        if not isinstance(topology, ECBL) or topology.block_count != len(initial):
            raise ValueError("expected ecbl/v1 for the original real block IDs")
        decoder = Decoder(topology, problem)
        _, projected = decoder.decode(self.sizes, initial[:, :2])
        self.initial = State(topology, decoder, projected if supplied else initial.copy())

    def features(self, state, phase):
        raw = state.raw
        low = raw[:, :2].min(axis=0)
        far = raw[:, :2] + raw[:, 2:]
        high = far.max(axis=0)
        extent = (high - low) / self.objective.scale
        flags = self.problem.constraints
        touches = np.column_stack((raw[:, 0] - low[0], high[0] - far[:, 0],
                                   high[1] - far[:, 1], raw[:, 1] - low[1])) < 1e-6
        required = (flags[:, 4, None] & np.array([1, 2, 4, 8])) != 0
        misses = (required & ~touches).any(axis=1).sum() / max(1, required.any(axis=1).sum())
        wire = self.objective.wire(raw) / self.objective.wire_reference
        return np.array([np.log1p(len(raw)) / 5, *np.log1p(extent),
                         np.log1p(extent.prod()), np.log1p(wire), misses,
                         flags[:, 1].mean(), state.topology.active_count / len(raw) - 1, phase])

    def choices(self, state, step, horizon, limit, rng, deadline_reached):
        """Decode a bounded menu at reference sizes. No LP, score or optimized state."""
        base = self.features(state, (step % horizon) / horizon)
        topology = state.topology
        actions = topology.edits(self.problem)
        options, features = [], []
        n = self.problem.block_count
        if n < 2 or self.problem.constraints[:, 1].all():
            return base, np.empty((0, len(MOVE_FEATURES))), options
        for index in rng.permutation(len(actions)):
            if deadline_reached():
                break
            action = actions[index]
            proposal = topology.edited(action)
            try:
                decoder = Decoder(proposal, self.problem)
                _, layout = decoder.decode(self.sizes, state.raw[:, :2])
            except Incompatible:
                continue
            candidate = State(proposal, decoder, layout)
            kind, i, j = action
            a, b = topology.order[i], topology.order[j]
            attrs = self.problem.constraints
            areas = self.problem.area_targets
            both = a < n and b < n and a != b
            context = [i / max(1, len(topology.order)-1),
                       areas[a] / self.objective.area_reference if a < n else 0.,
                       areas[b] / self.objective.area_reference if b < n else 0.,
                       both and attrs[a, 3] > 0 and attrs[a, 3] == attrs[b, 3],
                       both and attrs[a, 2] > 0 and attrs[a, 2] == attrs[b, 2],
                       self.connections[a, b] if both else 0.,
                       topology.direction[i], topology.cover[i] / max(1, topology.active_count),
                       (proposal.active_count-topology.active_count) / n]
            delta = self.features(candidate, base[-1])[1:6] - base[1:6]
            types = [kind == k for k in ("swap", "swap_fb", "turn", "grow", "shrink")]
            features.append(np.r_[base, delta, types, context])
            options.append((action, candidate))
            if len(options) == limit:
                break
        return base, np.asarray(features).reshape(-1, len(MOVE_FEATURES)), options
