"""Learned finalist scorer using real sizing labels and CBL/HyperGCN state."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from project.ml.layout_refinement.experiments.versions.v043_action_attention_refinement.policy import (
    ActionAttentionPolicy,
)


class FinalistSelector(nn.Module):
    """Rank archive candidates by predicted relative sized cost.

    The backbone is initialized from the v043 action-attention policy.  Its
    graph encoder already sees static relations, dynamic layout geometry and
    per-block CBL records.  The selector adds a query-conditioned candidate
    representation and raw-cost context; actual sized costs are used only as
    training targets.
    """

    format = "ecbl_finalist_selector/v1"

    def __init__(self, action_features, *, hidden=48, layers=2):
        super().__init__()
        self.action_features = int(action_features)
        self.hidden = int(hidden)
        self.layers = int(layers)
        self.backbone = ActionAttentionPolicy(
            self.action_features,
            hidden=self.hidden,
            layers=self.layers,
        )
        self.quality_head = nn.Sequential(
            nn.LayerNorm(self.hidden * 3 + 4),
            nn.Linear(self.hidden * 3 + 4, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, 1),
        )
        nn.init.zeros_(self.quality_head[-1].bias)
        nn.init.normal_(self.quality_head[-1].weight, std=1e-3)
        self.metadata = {}

    @classmethod
    def from_action_policy(cls, path):
        policy = ActionAttentionPolicy.load(path)
        model = cls(
            policy.action_features,
            hidden=policy.hidden,
            layers=policy.layers,
        )
        model.backbone.load_state_dict(policy.state_dict())
        model.metadata = dict(policy.metadata)
        model.metadata["selector_initialization"] = dict(
            policy_format=policy.format,
            action_features=policy.action_features,
            hidden=policy.hidden,
            layers=policy.layers,
        )
        return model

    def score_candidates(
        self,
        graph,
        problem,
        root_layout,
        root_topology,
        candidate_layouts,
        candidate_topologies,
        candidate_raw_costs,
        root_raw_cost,
    ):
        if len(candidate_layouts) != len(candidate_topologies):
            raise ValueError("candidate layouts and topologies must align")
        if not candidate_layouts:
            raise ValueError("at least one finalist candidate is required")
        raw_costs = np.asarray(candidate_raw_costs, dtype=np.float64)
        if raw_costs.shape != (len(candidate_layouts),):
            raise ValueError("one raw cost is required per candidate")
        if (
            not np.isfinite(raw_costs).all()
            or (raw_costs <= 0).any()
            or not np.isfinite(root_raw_cost)
            or root_raw_cost <= 0
        ):
            raise ValueError("finalist raw costs must be finite and positive")
        _, root_global = self.backbone.encode(
            graph,
            problem,
            [root_layout],
            [root_topology],
        )
        _, candidate_global = self.backbone.encode(
            graph,
            problem,
            candidate_layouts,
            candidate_topologies,
        )
        return self.score_embeddings(
            root_global,
            candidate_global,
            raw_costs,
            root_raw_cost,
        )

    def score_embeddings(
        self,
        root_global,
        candidate_global,
        candidate_raw_costs,
        root_raw_cost,
    ):
        raw_costs = np.asarray(candidate_raw_costs, dtype=np.float64)
        if (
            not np.isfinite(raw_costs).all()
            or (raw_costs <= 0).any()
            or not np.isfinite(root_raw_cost)
            or root_raw_cost <= 0
        ):
            raise ValueError("finalist raw costs must be finite and positive")
        order = np.argsort(raw_costs, kind="stable")
        ranks = np.empty(len(raw_costs), dtype=np.float64)
        ranks[order] = np.arange(len(raw_costs), dtype=np.float64)
        raw_features = np.c_[
            np.log(raw_costs / max(float(root_raw_cost), 1e-12)),
            raw_costs / max(float(raw_costs.min()), 1e-12) - 1.,
            ranks / max(1, len(raw_costs) - 1),
            float(root_raw_cost) / np.maximum(raw_costs, 1e-12),
        ]
        root_global = root_global.expand(len(candidate_global), -1)
        features = torch.cat(
            (
                candidate_global,
                root_global,
                candidate_global - root_global,
                torch.as_tensor(raw_features, dtype=torch.float32),
            ),
            dim=-1,
        )
        raw_component = torch.as_tensor(
            raw_features[:, 0],
            dtype=torch.float32,
        )
        return raw_component + self.quality_head(features).squeeze(-1)

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise ValueError("refusing to overwrite finalist selector")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                format=self.format,
                action_features=self.action_features,
                hidden=self.hidden,
                layers=self.layers,
                state_dict=self.state_dict(),
                metadata=self.metadata,
            ),
            path,
        )

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=False)
        if data.get("format") != cls.format:
            raise ValueError("expected ecbl_finalist_selector/v1")
        model = cls(
            data["action_features"],
            hidden=int(data["hidden"]),
            layers=int(data["layers"]),
        )
        model.load_state_dict(data["state_dict"])
        model.metadata = dict(data["metadata"])
        model.eval()
        return model
