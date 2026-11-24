"""GA refinement using query-key attention over the full candidate set."""

import numpy as np
import torch

from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.environment import (
    RelationalEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.operators import (
    action_blocks,
)
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.hypergraph import (
    HyperGraph,
)
from project.ml.layout_refinement.experiments.versions.v041_semantic_ga_ppo.genome import (
    Individual,
)
from project.ml.layout_refinement.experiments.versions.v042_sizing_aware_accept_reject.search import (
    GARLConfig,
    HypergraphGARefiner,
    _menu_features,
    _state_context,
)


class ActionAttentionGARefiner(HypergraphGARefiner):
    """Replace binary acceptance with attention over every legal refinement action."""

    def __init__(
        self,
        *args,
        improvement_only=True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.improvement_only = bool(improvement_only)

    def refine(self, problem, initial, budget):
        result = super().refine(problem, initial, budget)
        result.diagnostics.update(
            phase="action_attention_ga_refinement",
            rl_action="softmax over complete legal ECBL menu",
            improvement_only=self.improvement_only,
            state_cbl_features=True,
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
        best = individual
        root_raw = float(environment.root.raw_cost)
        best_raw = float(best.raw_cost)
        used = 0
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
                best_raw,
                step,
                self.config.rl_steps,
            )
            blocks = [action_blocks(current.topology, action) for action in actions]
            context = _state_context(
                current.raw_cost,
                root_raw,
                best_raw,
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
                if self.improvement_only:
                    if not improving.any():
                        break
                    logits = logits.masked_fill(
                        torch.as_tensor(~improving),
                        float("-inf"),
                    )
                distribution = torch.distributions.Categorical(logits=logits)
                chosen = int(
                    distribution.sample() if sample else torch.argmax(logits)
                )
            current = candidates[chosen]
            candidate = Individual(
                current.topology,
                float(current.raw_cost),
                age=0,
                lineage=f"attention:{step}",
                evaluated=len(candidates),
            )
            archive[candidate.topology] = candidate
            if candidate.raw_cost < best.raw_cost - 1e-12:
                best = candidate
            best_raw = min(best_raw, candidate.raw_cost)
        return best, used


__all__ = ["ActionAttentionGARefiner", "GARLConfig"]
