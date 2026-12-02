"""Action-RL archive generation with real sizing probes."""

import time

from project.ml.layout_refinement.experiments.versions.v002_fixed_rooms.checks import (
    check_layout,
)
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    evaluate_sizes,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import (
    CalibratedObjective,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.environment import (
    RelationalEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v045_diverse_archive.search import (
    DiverseArchiveGARefiner,
)


class SizingProbeArchiveGARefiner(DiverseArchiveGARefiner):
    """Probe real sizing costs for selected trajectory candidates.

    A probe is charged to the same sizing/geometry counters used by the final
    evaluation.  Its layout is cached, so the final phase reuses the result
    instead of solving the same topology twice.
    """

    def __init__(self, *args, probe_budget=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe_budget = int(probe_budget)
        if self.probe_budget < 0:
            raise ValueError("probe budget must be nonnegative")
        self._probe_rows = []

    def refine(self, problem, initial, budget):
        self._probe_rows = []
        result = super().refine(problem, initial, budget)
        result.diagnostics.update(
            phase="sizing_probe_diverse_archive",
            probe_budget=self.probe_budget,
            sizing_probes=self._probe_rows,
            sizing_probe_cache_size=len(self._sizing_probe_cache),
        )
        return result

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
        if (
            self.probe_budget <= 0
            or self._extra_sizing_evaluations >= self.probe_budget
            or best_node is None
            or best.topology == initial.topology
        ):
            return
        key = repr(best.topology)
        if key in self._sizing_probe_cache:
            return
        probe_environment = RelationalEnvironment(
            problem,
            initial.layout,
            2.0,
            self.reference_model,
            None,
            best.topology,
            objective=CalibratedObjective(problem, self.reference_model),
            global_limit=self.config.global_limit,
            global_every=self.config.global_every,
            random_global=self.config.random_global,
            feature_period=8,
        )
        started = time.perf_counter()
        outcome = evaluate_sizes(
            probe_environment,
            probe_environment.state(best_node),
            self.geometry_config,
            self.annealing,
            4,
            started + 4. * budget.geometry_max_seconds,
            budget.geometry_max_seconds,
            budget.seed + self._extra_sizing_evaluations * 104729,
        )
        valid = (
            outcome.layout is not None
            and check_layout(problem, outcome.layout).is_feasible
        )
        cost = (
            float(objective.measure(outcome.layout)[0])
            if valid
            else float("inf")
        )
        self._sizing_probe_cache[key] = dict(
            valid=bool(valid),
            layout=outcome.layout.copy() if valid else None,
            cost=cost,
        )
        self._extra_sizing_evaluations += 1
        self._extra_geometry_calls += int(outcome.calls)
        self._extra_lp_calls += int(outcome.lp_calls)
        self._probe_rows.append(
            dict(
                topology=key,
                raw_cost=float(best.raw_cost),
                sized_cost=cost,
                valid=bool(valid),
                lp_calls=int(outcome.lp_calls),
                geometry_calls=int(outcome.calls),
            )
        )

    def _select_finalists(
        self,
        archive,
        initial,
        problem,
        sizes,
        reference_xy,
        objective,
    ):
        selected = super()._select_finalists(
            archive,
            initial,
            problem,
            sizes,
            reference_xy,
            objective,
        )
        probed = [
            item
            for item in archive.values()
            if repr(item.topology) in self._sizing_probe_cache
            and self._sizing_probe_cache[repr(item.topology)]["valid"]
        ]
        if not probed:
            return selected
        probed.sort(
            key=lambda item: self._sizing_probe_cache[repr(item.topology)]["cost"]
        )
        candidate = probed[0]
        if any(item.topology == candidate.topology for item in selected):
            return selected
        if len(selected) >= self.config.finalists:
            selected[-1] = candidate
        else:
            selected.append(candidate)
        return selected


__all__ = ["SizingProbeArchiveGARefiner"]
