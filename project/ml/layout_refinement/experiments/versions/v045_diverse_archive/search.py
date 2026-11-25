"""Action-RL archive search with deterministic and stochastic trajectories."""

import numpy as np
import torch

from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.environment import (
    RelationalEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.operators import (
    action_blocks,
)
from project.ml.layout_refinement.experiments.versions.v041_semantic_ga_ppo.genome import (
    Individual,
)
from project.ml.layout_refinement.experiments.versions.v042_sizing_aware_accept_reject.search import (
    _menu_features,
    _state_context,
)
from project.ml.layout_refinement.experiments.versions.v044_finalist_selector.search import (
    FinalistSelectorGARefiner,
)


class DiverseArchiveGARefiner(FinalistSelectorGARefiner):
    """Generate a safety trajectory plus exploratory archive trajectories."""

    def __init__(
        self,
        *args,
        trajectories=2,
        exploration_temperature=1.0,
        allow_regression_steps=1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.trajectories = int(trajectories)
        self.exploration_temperature = float(exploration_temperature)
        self.allow_regression_steps = int(allow_regression_steps)
        if (
            self.trajectories < 1
            or self.exploration_temperature <= 0
            or self.allow_regression_steps < 0
        ):
            raise ValueError("invalid diverse archive configuration")
        self._rl_stats = []

    def refine(self, problem, initial, budget):
        self._rl_stats = []
        result = super().refine(problem, initial, budget)
        result.diagnostics.update(
            phase="diverse_action_archive",
            trajectories=self.trajectories,
            exploration_temperature=self.exploration_temperature,
            allow_regression_steps=self.allow_regression_steps,
            rl_archive_stats=self._rl_stats,
        )
        return result

    def _rl_refine(
        self,
        problem,
        initial,
        objective,
        individual,
        graph,
        budget,
        rng,
        archive,
        *,
        sample,
    ):
        used = 0
        best = individual
        best_node = None
        best_raw = float(individual.raw_cost)
        transition_count = 0
        regression_count = 0
        improved_steps = 0
        for trajectory_index in range(self.trajectories):
            environment = RelationalEnvironment(
                problem,
                initial.layout,
                2.0,
                self.reference_model,
                None,
                individual.topology,
                objective=objective,
                global_limit=self.config.global_limit,
                global_every=self.config.global_every,
                random_global=self.config.random_global,
                feature_period=8,
            )
            current = environment.root
            root_raw = float(environment.root.raw_cost)
            trajectory_best_raw = root_raw
            degradations = 0
            for step in range(self.config.rl_steps):
                candidates, actions = environment.candidates(
                    current,
                    self.config.candidate_pool,
                    self.config.guided_swaps,
                    16384,
                    4096,
                    rng,
                    lambda: False,
                )
                used += len(candidates)
                if not candidates:
                    break
                features = _menu_features(
                    current,
                    candidates,
                    root_raw,
                    min(best_raw, trajectory_best_raw),
                    step,
                    self.config.rl_steps,
                )
                blocks = [
                    action_blocks(current.topology, action)
                    for action in actions
                ]
                context = _state_context(
                    current.raw_cost,
                    root_raw,
                    min(best_raw, trajectory_best_raw),
                    step,
                    self.config.rl_steps,
                    len(candidates),
                    self.config.candidate_pool,
                )
                with torch.no_grad():
                    logits, _ = self.policy.score_actions(
                        graph,
                        problem,
                        current.raw,
                        current.topology,
                        [node.raw for node in candidates],
                        [node.topology for node in candidates],
                        features,
                        [pair[0] for pair in blocks],
                        [pair[1] for pair in blocks],
                        context,
                    )
                improving = np.asarray(
                    [node.raw_cost < current.raw_cost - 1e-12 for node in candidates]
                )
                if trajectory_index == 0 or degradations >= self.allow_regression_steps:
                    if not improving.any():
                        break
                    if trajectory_index == 0:
                        logits = logits.masked_fill(
                            torch.as_tensor(~improving),
                            float("-inf"),
                        )
                        chosen = int(torch.argmax(logits))
                    else:
                        if not improving.any():
                            break
                        mask = torch.as_tensor(~improving)
                        logits = logits.masked_fill(mask, float("-inf"))
                        distribution = torch.distributions.Categorical(
                            logits=logits / self.exploration_temperature
                        )
                        chosen = int(distribution.sample())
                else:
                    distribution = torch.distributions.Categorical(
                        logits=logits / self.exploration_temperature
                    )
                    chosen = int(distribution.sample())
                candidate = candidates[chosen]
                transition_count += 1
                if candidate.raw_cost > current.raw_cost + 1e-12:
                    regression_count += 1
                    degradations += 1
                elif candidate.raw_cost < current.raw_cost - 1e-12:
                    improved_steps += 1
                candidate_individual = Individual(
                    candidate.topology,
                    float(candidate.raw_cost),
                    age=0,
                    lineage=f"rl-diverse:{trajectory_index}:{step}",
                    evaluated=len(candidates),
                )
                archive[candidate_individual.topology] = candidate_individual
                current = candidate
                trajectory_best_raw = min(
                    trajectory_best_raw,
                    float(candidate.raw_cost),
                )
                if candidate.raw_cost < best.raw_cost - 1e-12:
                    best = candidate_individual
                    best_node = candidate
                best_raw = min(best_raw, float(candidate.raw_cost))
        self._after_trajectories(
            problem,
            initial,
            objective,
            best,
            best_node,
            archive,
            budget,
            rng,
        )
        self._rl_stats.append(
            dict(
                transitions=transition_count,
                regressions=regression_count,
                improved_steps=improved_steps,
                trajectories=self.trajectories,
            )
        )
        return best, used

    def _after_trajectories(
        self,
        problem,
        initial,
        objective,
        best,
        best_node,
        archive,
        budget,
        rng,
    ):
        """Optional hook for sizing probes after a set of trajectories."""


__all__ = ["DiverseArchiveGARefiner"]
