"""GA with action-RL proposals instead of a post-GA local trajectory."""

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


class RLProposalGARefiner(FinalistSelectorGARefiner):
    """Use action attention to propose legal offspring from GA parents."""

    def __init__(
        self,
        *args,
        proposal_probability=.6,
        proposal_temperature=1.,
        proposal_candidate_pool=4,
        proposal_improvement_only=True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.proposal_probability = float(proposal_probability)
        self.proposal_temperature = float(proposal_temperature)
        self.proposal_candidate_pool = int(proposal_candidate_pool)
        self.proposal_improvement_only = bool(proposal_improvement_only)
        if not 0 <= self.proposal_probability <= 1:
            raise ValueError("proposal probability must be in [0, 1]")
        if self.proposal_temperature <= 0:
            raise ValueError("proposal temperature must be positive")
        if self.proposal_candidate_pool < 1:
            raise ValueError("proposal candidate pool must be positive")
        self._proposal_stats = []
        self._proposal_caches = {}

    def refine(self, problem, initial, budget):
        self._proposal_stats = []
        self._proposal_caches = {}
        self._archive_topologies = set()
        result = super().refine(problem, initial, budget)
        result.diagnostics.update(
            phase="rl_proposal_ga",
            proposal_probability=self.proposal_probability,
            proposal_temperature=self.proposal_temperature,
            rl_proposal_stats=self._proposal_stats,
        )
        return result

    def _ga_offspring(
        self,
        population,
        problem,
        objective,
        sizes,
        reference_xy,
        initial,
        rng,
        graph,
    ):
        if rng.random() >= self.proposal_probability:
            child, fallback_used = super()._ga_offspring(
                population,
                problem,
                objective,
                sizes,
                reference_xy,
                initial,
                rng,
                graph,
            )
            return child, fallback_used
        parent = self._tournament(population, rng)
        key = repr(parent.topology)
        cached = self._proposal_caches.get(key)
        if cached:
            while cached:
                candidate = cached.pop(0)
                if candidate.topology not in self._archive_topologies:
                    self._archive_topologies.add(candidate.topology)
                    self._proposal_stats.append(
                        dict(
                            source="proposal_cache",
                            candidates=0,
                            sampled=False,
                            parent_raw=float(parent.raw_cost),
                            child_raw=float(candidate.raw_cost),
                        )
                    )
                    return Individual(
                        candidate.topology,
                        float(candidate.raw_cost),
                        age=0,
                        lineage="rl_proposal",
                        evaluated=0,
                    ), 0
            self._proposal_caches.pop(key, None)
        environment = RelationalEnvironment(
            problem,
            initial.layout,
            2.0,
            self.reference_model,
            None,
            parent.topology,
            objective=objective,
            global_limit=self.config.global_limit,
            global_every=self.config.global_every,
            random_global=self.config.random_global,
            feature_period=8,
        )
        candidates, actions = environment.candidates(
            environment.root,
            self.proposal_candidate_pool,
            self.config.guided_swaps,
            16384,
            4096,
            rng,
            lambda: False,
        )
        used = len(candidates)
        if not candidates:
            self._proposal_stats.append(
                dict(
                    source="fallback",
                    candidates=0,
                    sampled=False,
                )
            )
            return super()._ga_offspring(
                population,
                problem,
                objective,
                sizes,
                reference_xy,
                initial,
                rng,
                graph,
            )
        if self.proposal_improvement_only:
            improving = [
                index
                for index, candidate in enumerate(candidates)
                if candidate.raw_cost < parent.raw_cost - 1e-12
            ]
            if not improving:
                self._proposal_stats.append(
                    dict(
                        source="fallback_no_improvement",
                        candidates=len(candidates),
                        sampled=False,
                    )
                )
                child, fallback_used = super()._ga_offspring(
                    population,
                    problem,
                    objective,
                    sizes,
                    reference_xy,
                    initial,
                    rng,
                    graph,
                )
                return child, used + fallback_used
            candidates = [candidates[index] for index in improving]
            actions = [actions[index] for index in improving]
        features = _menu_features(
            environment.root,
            candidates,
            parent.raw_cost,
            parent.raw_cost,
            0,
            1,
        )
        pairs = [
            action_blocks(environment.root.topology, action)
            for action in actions
        ]
        context = _state_context(
            parent.raw_cost,
            parent.raw_cost,
            parent.raw_cost,
            0,
            1,
            len(candidates),
            self.config.candidate_pool,
        )
        with torch.no_grad():
            logits, _ = self.policy.score_actions(
                graph,
                problem,
                environment.root.raw,
                environment.root.topology,
                [node.raw for node in candidates],
                [node.topology for node in candidates],
                features,
                [pair[0] for pair in pairs],
                [pair[1] for pair in pairs],
                context,
            )
            distribution = torch.distributions.Categorical(
                logits=logits / self.proposal_temperature
            )
            chosen = int(distribution.sample())
        ordered = np.argsort(
            logits.detach().cpu().numpy(),
            kind="stable",
        )[::-1]
        selected = candidates[chosen]
        remaining = [
            candidates[int(index)]
            for index in ordered
            if candidates[int(index)].topology not in self._archive_topologies
            and int(index) != chosen
        ]
        if remaining:
            self._proposal_caches[key] = remaining
        self._archive_topologies.add(selected.topology)
        child = Individual(
            selected.topology,
            float(selected.raw_cost),
            age=0,
            lineage="rl_proposal",
            evaluated=len(candidates),
        )
        self._proposal_stats.append(
            dict(
                source="action_attention",
                candidates=len(candidates),
                sampled=True,
                parent_raw=float(parent.raw_cost),
                child_raw=float(selected.raw_cost),
            )
        )
        return child, used


__all__ = ["RLProposalGARefiner"]
