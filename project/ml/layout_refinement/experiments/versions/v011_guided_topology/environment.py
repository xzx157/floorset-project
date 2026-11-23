"""Structured large proposal menus, canonical decoding and reusable scores."""

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from ..v003_topology_ppo.ecbl import Decoder, Incompatible
from ..v003_topology_ppo.environment import State, TopologyEnvironment as LegacyEnvironment
from ..v010_soft_observation.environment import MOVE_FEATURES
from .screening import FastScreen, Snapshot


@dataclass(eq=False)
class Node:
    topology: object
    raw: np.ndarray
    snapshot: Snapshot
    depth: int
    prior: float = .5
    origin: str = "initial"


class GuidedEnvironment:
    def __init__(self, problem, initial, extend_factor, topology=None):
        self.legacy = LegacyEnvironment(problem, initial, extend_factor, topology)
        self.problem, self.sizes, self.objective = problem, self.legacy.sizes, self.legacy.objective
        self.reference_xy = np.asarray(initial)[:, :2].copy()
        self.reference_xy.setflags(write=False)
        self.screen = FastScreen(self.objective, self.sizes)
        self.counts = Counter(topology_trials=0, fast_scores=0, duplicates=0, invalid=0)
        self.sources = Counter()
        self.cache, self.invalid = {}, set()
        root = self.legacy.initial.topology
        _, raw = Decoder(root, problem).decode(self.sizes, self.reference_xy)
        self.root = self._node(root, raw, 0, "initial")
        n = problem.block_count
        self.adjacency = np.zeros((n, n))
        np.add.at(self.adjacency, (self.screen.wire_a, self.screen.wire_b), self.screen.wire_weights)
        np.add.at(self.adjacency, (self.screen.wire_b, self.screen.wire_a), self.screen.wire_weights)
        np.fill_diagonal(self.adjacency, 0.)
        self.pin_mass = np.zeros(n)
        self.pin_target = np.zeros((n, 2))
        np.add.at(self.pin_mass, self.screen.pin_blocks, self.screen.pin_weights)
        np.add.at(self.pin_target, self.screen.pin_blocks,
                  problem.pins_pos[self.screen.pin_ids] * self.screen.pin_weights[:, None])

    def _node(self, topology, raw, depth, origin):
        raw.setflags(write=False)
        snapshot = self.screen.measure(raw, topology.active_count)
        node = Node(topology, raw, snapshot, depth, origin=origin)
        self.cache[topology] = node
        return node

    def state(self, node):
        return State(node.topology, Decoder(node.topology, self.problem), node.raw)

    @staticmethod
    def state_features(node, phase):
        features = node.snapshot.features.copy()
        features[8] = phase
        return features

    def _ordered_actions(self, node, guided_limit, rng):
        topology = node.topology
        n = self.problem.block_count
        flags = self.problem.constraints
        centers = node.raw[:, :2] + node.raw[:, 2:] / 2
        movable = np.flatnonzero(flags[:, 1] == 0)
        positions = {block: i for i, block in enumerate(topology.order) if block < n}
        mass = self.adjacency.sum(axis=1) + self.pin_mass
        desired = (self.adjacency @ centers + self.pin_target) / np.maximum(mass[:, None], 1e-12)
        desired[mass == 0] = centers[mass == 0]
        for group in np.unique(flags[:, 3]):
            if group > 0:
                members = np.flatnonzero(flags[:, 3] == group)
                if len(members) > 1:
                    desired[members] = .5 * desired[members] + .5 * centers[members].mean(axis=0)
        low = node.raw[:, :2].min(axis=0)
        high = (node.raw[:, :2] + node.raw[:, 2:]).max(axis=0)
        for axis, low_bit, high_bit in ((0, 1, 2), (1, 8, 4)):
            desired[(flags[:, 4] & low_bit) != 0, axis] = low[axis]
            desired[(flags[:, 4] & high_bit) != 0, axis] = high[axis]
        need = np.linalg.norm(centers - desired, axis=1) / self.objective.scale
        need += node.snapshot.boundary_misses.astype(float)
        buckets = {name: [] for name in ("guided_swap", "swap", "swap_fb", "turn", "grow", "shrink")}
        known = set()
        for block in sorted(movable, key=lambda a: (-need[a], int(a))):
            distances = np.abs(centers[movable] - desired[block]).sum(axis=1)
            for other in movable[np.argsort(distances, kind="stable")[:4]]:
                if block == other:
                    continue
                i, j = sorted((positions[int(block)], positions[int(other)]))
                action = ("swap", i, j)
                if action not in known:
                    buckets["guided_swap"].append((action, "guided_swap"))
                    known.add(action)
                if len(buckets["guided_swap"]) >= guided_limit:
                    break
            if len(buckets["guided_swap"]) >= guided_limit:
                break
        if guided_limit == 0:
            buckets["guided_swap"].clear()
            known.clear()
        local = topology.edits(self.problem)
        for index in rng.permutation(len(local)):
            action = local[index]
            kind, i, j = action
            if kind == "swap":
                action = (kind, min(i, j), max(i, j))
            if action not in known:
                buckets[kind].append((action, kind))
                known.add(action)
        for name, items in buckets.items():
            if name != "guided_swap":
                items.sort(key=lambda item: -max(
                    [need[topology.order[i]] for i in item[0][1:] if topology.order[i] < n] or [0.]))
            buckets[name] = deque(items)
        while any(buckets.values()):
            for items in buckets.values():
                if items:
                    yield items.popleft()

    def candidates(self, parent, pool_size, guided_limit, trial_limit, score_limit, rng, expired):
        candidates, actions = [], []
        for action, origin in self._ordered_actions(parent, guided_limit, rng):
            if (expired() or len(candidates) >= pool_size or self.counts["topology_trials"] >= trial_limit
                    or self.counts["fast_scores"] >= score_limit):
                break
            self.counts["topology_trials"] += 1
            proposal = parent.topology.edited(action)
            if proposal in self.cache or proposal in self.invalid:
                self.counts["duplicates"] += 1
                continue
            try:
                _, raw = Decoder(proposal, self.problem).decode(self.sizes, self.reference_xy)
                node = self._node(proposal, raw, parent.depth + 1, origin)
            except (Incompatible, ValueError):
                self.invalid.add(proposal)
                self.counts["invalid"] += 1
                continue
            self.counts["fast_scores"] += 1
            self.sources[origin] += 1
            candidates.append(node)
            actions.append(action)
        return candidates, actions

    def move_features(self, parent, candidates, actions, period):
        phase = (parent.depth % period) / period
        base = self.state_features(parent, phase)
        n = self.problem.block_count
        rows = []
        for candidate, (kind, i, j) in zip(candidates, actions):
            after = self.state_features(candidate, phase)
            a, b = parent.topology.order[i], parent.topology.order[j]
            both = a < n and b < n and a != b
            flags = self.problem.constraints
            context = [i / max(1, len(parent.topology.order) - 1),
                       self.problem.area_targets[a] / self.objective.area_reference if a < n else 0.,
                       self.problem.area_targets[b] / self.objective.area_reference if b < n else 0.,
                       both and flags[a, 3] > 0 and flags[a, 3] == flags[b, 3],
                       both and flags[a, 2] > 0 and flags[a, 2] == flags[b, 2],
                       self.legacy.connections[a, b] if both else 0., parent.topology.direction[i],
                       parent.topology.cover[i] / max(1, parent.topology.active_count),
                       (candidate.topology.active_count - parent.topology.active_count) / n]
            rows.append(np.r_[base, after[1:6] - base[1:6], after[9:13] - base[9:13],
                              [kind == k for k in ("swap", "swap_fb", "turn", "grow", "shrink")], context])
        return np.asarray(rows).reshape(-1, len(MOVE_FEATURES))
