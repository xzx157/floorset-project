"""Finalist selection with a learned real-sizing selector."""

import numpy as np
import torch

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import (
    ECBL,
)
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.genome import (
    decode_raw,
)
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.hypergraph import (
    HyperGraph,
)
from project.ml.layout_refinement.experiments.versions.v043_action_attention_refinement.search import (
    ActionAttentionGARefiner,
)


class FinalistSelectorGARefiner(ActionAttentionGARefiner):
    """Keep raw safety slots and fill remaining finalists by sizing prediction."""

    def __init__(
        self,
        *args,
        selector=None,
        raw_slots=3,
        selector_slots=3,
        selector_pool=12,
        selector_explore=True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.selector = selector
        self.raw_slots = int(raw_slots)
        self.selector_slots = int(selector_slots)
        self.selector_pool = int(selector_pool)
        self.selector_explore = bool(selector_explore)
        if self.raw_slots < 0 or self.selector_slots < 0 or self.selector_pool < 1:
            raise ValueError("invalid finalist slot/pool counts")
        self._last_selection_info = {}

    def refine(self, problem, initial, budget):
        self._last_selection_info = {}
        result = super().refine(problem, initial, budget)
        result.diagnostics.update(
            phase="sizing_labeled_finalist_selection",
            selector_metadata=(
                dict(self.selector.metadata) if self.selector is not None else None
            ),
            raw_slots=self.raw_slots,
            selector_slots=self.selector_slots,
            selector_pool=self.selector_pool,
            selector_explore=self.selector_explore,
            finalist_selection=self._last_selection_info,
        )
        return result

    def _select_finalists(
        self,
        archive,
        initial,
        problem,
        sizes,
        reference_xy,
        objective,
    ):
        items = [
            item for item in sorted(archive.values(), key=lambda item: item.raw_cost)
            if item.topology != initial.topology
        ]
        if self.selector is None or not items:
            selected = items[: self.config.finalists]
            self._last_selection_info = dict(
                mode="raw",
                raw_count=len(selected),
                selector_count=0,
            )
            return selected

        limit = min(self.config.finalists, len(items))
        raw_count = min(self.raw_slots, limit)
        raw_top = items[:raw_count]
        root_topology = (
            initial.topology
            if initial.topology is not None
            else ECBL.from_layout(initial.layout, extend_factor=2.)
        )
        root_layout = decode_raw(problem, root_topology, sizes, reference_xy)
        if root_layout is None:
            root_layout = initial.layout
        root_raw = float(objective.measure(root_layout)[0])
        graph = HyperGraph.from_problem(problem)
        candidate_rows = []
        for item in items[: self.selector_pool]:
            raw = decode_raw(problem, item.topology, sizes, reference_xy)
            if raw is not None:
                candidate_rows.append((item, raw))
        if not candidate_rows:
            self._last_selection_info = dict(
                mode="raw_fallback",
                raw_count=len(raw_top),
                selector_count=0,
            )
            return raw_top

        with torch.no_grad():
            scores = self.selector.score_candidates(
                graph,
                problem,
                root_layout,
                root_topology,
                [raw for _, raw in candidate_rows],
                [item.topology for item, _ in candidate_rows],
                [item.raw_cost for item, _ in candidate_rows],
                root_raw,
            )
        scores = scores.detach().cpu().numpy()
        ranked = [
            candidate_rows[int(index)][0]
            for index in np.argsort(scores, kind="stable")
        ]
        selected = list(raw_top)
        selected_topologies = {item.topology for item in selected}
        selector_count = 0
        selector_ranked = (
            [item for item in ranked if item.topology not in selected_topologies]
            if self.selector_explore
            else ranked
        )
        for item in selector_ranked:
            if len(selected) >= limit or selector_count >= self.selector_slots:
                break
            if item.topology not in selected_topologies:
                selected.append(item)
                selected_topologies.add(item.topology)
                selector_count += 1
        if len(selected) < limit:
            for item in items:
                if item.topology not in selected_topologies:
                    selected.append(item)
                    selected_topologies.add(item.topology)
                    if len(selected) >= limit:
                        break
        self._last_selection_info = dict(
            mode="raw_plus_sizing_selector",
            raw_count=len(raw_top),
            selector_count=selector_count,
            raw_costs=[float(item.raw_cost) for item in raw_top],
            selector_costs=[
                float(item.raw_cost)
                for item in selected
                if item not in raw_top
            ],
        )
        return selected
