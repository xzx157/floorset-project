"""ECBL graph environment with global relocation and relational action features."""

from collections import Counter, deque

import numpy as np

from ..v003_topology_ppo.ecbl import Decoder, Incompatible
from ..v010_soft_observation.environment import MOVE_FEATURES as ACTOR_MOVE_FEATURES
from ..v011_guided_topology.environment import GuidedEnvironment
from ..v013_calibrated_quality.environment import CalibratedEnvironment
from .operators import ACTION_KINDS, action_blocks, apply_action


EXTRA_MOVE_FEATURES = (
    "relocate_action",
    "source_position_fraction",
    "destination_position_fraction",
    "insertion_distance_fraction",
    "source_area_fraction",
    "destination_area_fraction",
    "source_connection_fraction",
    "destination_connection_fraction",
    "source_pin_fraction",
    "destination_pin_fraction",
    "source_boundary_need",
    "destination_boundary_need",
    "source_group_size_fraction",
    "destination_group_size_fraction",
    "source_mib_size_fraction",
    "destination_mib_size_fraction",
    "active_room_delta_fraction",
    "menu_need_gap",
)

RELATIONAL_MOVE_FEATURES = tuple(ACTOR_MOVE_FEATURES) + EXTRA_MOVE_FEATURES


class RelationalEnvironment(CalibratedEnvironment):
    """Calibrated ECBL search with a stronger global neighborhood."""

    def __init__(
        self,
        problem,
        initial,
        extend_factor,
        reference_model,
        post_model=None,
        topology=None,
        *,
        objective=None,
        global_limit=24,
        global_every=3,
        random_global=8,
        feature_period=8,
    ):
        if global_limit < 0 or global_every < 1 or random_global < 0 or feature_period < 1:
            raise ValueError("invalid global proposal allocation")
        self.global_limit = int(global_limit)
        self.global_every = int(global_every)
        self.random_global = int(random_global)
        self._feature_period = int(feature_period)
        super().__init__(
            problem,
            initial,
            extend_factor,
            reference_model,
            post_model,
            topology,
            objective=objective,
        )
        self.counts.update(
            global_swap=0,
            global_relocate=0,
        )

    def _structural_need(self, node):
        centers = node.raw[:, :2] + node.raw[:, 2:] / 2
        mass = self.adjacency.sum(axis=1) + self.pin_mass
        desired = np.divide(
            self.adjacency @ centers + self.pin_target,
            np.maximum(mass[:, None], 1e-12),
        )
        desired[mass == 0] = centers[mass == 0]
        flags = self.problem.constraints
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
        return centers, desired, need

    def _global_actions(self, node, rng):
        """Yield structure-guided and stochastic global ECBL edits."""
        n = self.problem.block_count
        flags = self.problem.constraints
        movable = np.flatnonzero(flags[:, 1] == 0)
        if len(movable) < 2:
            return
        centers, desired, need = self._structural_need(node)
        positions = {
            int(block): index
            for index, block in enumerate(node.topology.order[: node.topology.active_count])
            if block < n
        }
        movable_positions = np.asarray(
            [positions[int(block)] for block in movable if int(block) in positions],
            dtype=int,
        )
        if len(movable_positions) < 2:
            return
        yield ("swap", int(movable_positions[0]), int(movable_positions[-1]))
        ordered_blocks = sorted(movable, key=lambda block: (-need[int(block)], int(block)))
        for block in ordered_blocks:
            source = positions.get(int(block))
            if source is None:
                continue
            ranked = sorted(
                (
                    float(np.abs(centers[other] - desired[int(block)]).sum()),
                    positions[int(other)],
                )
                for other in movable
                if int(other) != int(block) and int(other) in positions
            )
            for _, destination in ranked[:2]:
                if destination != source:
                    yield ("swap", int(source), int(destination))
            if len(ranked) > 2:
                yield ("relocate", int(source), int(ranked[-1][1]))
        for _ in range(self.random_global):
            pair = rng.choice(movable_positions, size=2, replace=False)
            left, right = sorted(int(value) for value in pair)
            if right - left > 1:
                yield ("swap", left, right)
        for _ in range(max(1, self.random_global // 2)):
            source = int(rng.integers(len(node.topology.order)))
            destination = int(rng.integers(len(node.topology.order)))
            if source != destination:
                yield ("relocate", source, destination)

    def _ordered_actions(self, node, guided_limit, rng):
        globals_ = deque()
        seen = set()
        for action in self._global_actions(node, rng):
            if action not in seen and len(globals_) < self.global_limit:
                origin = (
                    "global_relocate"
                    if action[0] == "relocate"
                    else "global_swap"
                )
                globals_.append((action, origin))
                seen.add(action)
        locals_ = deque(super()._ordered_actions(node, guided_limit, rng))
        emitted = 0
        while globals_ or locals_:
            take_global = bool(globals_) and emitted % self.global_every == self.global_every - 1
            queue = globals_ if take_global or not locals_ else locals_
            action, origin = queue.popleft()
            if action in seen and queue is locals_:
                continue
            seen.add(action)
            emitted += 1
            yield action, origin

    def candidates(self, parent, pool_size, guided_limit, trial_limit, score_limit, rng, expired):
        candidates, actions = [], []
        for action, origin in self._ordered_actions(parent, guided_limit, rng):
            if (
                expired()
                or len(candidates) >= pool_size
                or self.counts["topology_trials"] >= trial_limit
                or self.counts["fast_scores"] >= score_limit
            ):
                break
            self.counts["topology_trials"] += 1
            try:
                proposal = apply_action(parent.topology, action)
            except ValueError:
                self.counts["invalid"] += 1
                continue
            if proposal in self.cache or proposal in self.invalid:
                self.counts["duplicates"] += 1
                continue
            try:
                _, raw = Decoder(proposal, self.problem).decode(self.sizes, self.reference_xy)
                node = self._node(proposal, raw, parent.depth + 1, action[0])
            except (Incompatible, ValueError):
                self.invalid.add(proposal)
                self.counts["invalid"] += 1
                continue
            node.action = tuple(action)
            self.counts["fast_scores"] += 1
            source = origin
            self.sources[source] += 1
            if source in self.counts:
                self.counts[source] += 1
            candidates.append(node)
            actions.append(action)
        if candidates:
            features = self.relational_move_features(parent, candidates, actions)
            for node, row in zip(candidates, features):
                node.relation_features = np.asarray(row, dtype=np.float64)
                node.relation_features.setflags(write=False)
                node.actor_features = node.relation_features[: len(ACTOR_MOVE_FEATURES)]
                node.actor_features.setflags(write=False)
        return candidates, actions

    def relational_move_features(self, parent, candidates, actions):
        base = self.move_features(parent, candidates, actions, self._feature_period)
        n = max(1, self.problem.block_count)
        flags = self.problem.constraints
        area_total = max(float(self.problem.area_targets.sum()), 1e-12)
        connection_total = max(float(self.adjacency.sum()), 1e-12)
        pin_total = max(float(self.pin_mass.sum()), 1e-12)
        rows = []
        for candidate, action in zip(candidates, actions):
            kind, source, destination = action
            a, b = action_blocks(parent.topology, action)
            real_a = a < n
            real_b = b < n
            group_sizes = {
                int(group): max(1, int((flags[:, 3] == group).sum()))
                for group in np.unique(flags[:, 3])
                if group > 0
            }
            mib_sizes = {
                int(group): max(1, int((flags[:, 2] == group).sum()))
                for group in np.unique(flags[:, 2])
                if group > 0
            }
            source_group = group_sizes.get(int(flags[a, 3]), 1) if real_a else 1
            destination_group = group_sizes.get(int(flags[b, 3]), 1) if real_b else 1
            source_mib = mib_sizes.get(int(flags[a, 2]), 1) if real_a else 1
            destination_mib = mib_sizes.get(int(flags[b, 2]), 1) if real_b else 1
            menu_need_gap = (
                float(np.clip((candidate.raw_cost - parent.raw_cost) / max(parent.raw_cost, 1e-12), -10., 10.))
                if candidate.raw_cost >= parent.raw_cost
                else 0.
            )
            extra = np.asarray(
                (
                    float(kind == "relocate"),
                    source / max(1, len(parent.topology.order) - 1),
                    destination / max(1, len(parent.topology.order) - 1),
                    abs(source - destination) / max(1, len(parent.topology.order) - 1),
                    float(self.problem.area_targets[a]) / area_total if real_a else 0.,
                    float(self.problem.area_targets[b]) / area_total if real_b else 0.,
                    float(self.adjacency[int(a)].sum()) / connection_total if real_a else 0.,
                    float(self.adjacency[int(b)].sum()) / connection_total if real_b else 0.,
                    float(self.pin_mass[int(a)]) / pin_total if real_a else 0.,
                    float(self.pin_mass[int(b)]) / pin_total if real_b else 0.,
                    float(bool(flags[int(a), 4])) if real_a else 0.,
                    float(bool(flags[int(b), 4])) if real_b else 0.,
                    source_group / n,
                    destination_group / n,
                    source_mib / n,
                    destination_mib / n,
                    (candidate.topology.active_count - parent.topology.active_count) / n,
                    menu_need_gap,
                ),
                dtype=np.float64,
            )
            if not np.isfinite(extra).all():
                raise ValueError("non-finite relational action feature")
            rows.append(np.r_[base[len(rows)], extra])
        result = np.asarray(rows, dtype=np.float64)
        if result.shape[1] != len(RELATIONAL_MOVE_FEATURES):
            raise ValueError(
                f"unexpected relational feature width {result.shape[1]}; "
                f"expected {len(RELATIONAL_MOVE_FEATURES)}"
            )
        return result
