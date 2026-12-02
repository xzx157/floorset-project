"""HyperGCN policy with explicit binary accept/reject actions."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.hypergraph import (
    HypergraphPolicy,
)


class AcceptRejectPolicy(HypergraphPolicy):
    format = "sizing_aware_actor_critic/v1"

    def __init__(self, action_features, *, hidden=48, layers=2):
        super().__init__(action_features, hidden=hidden, layers=layers)
        self.accept_linear = nn.Sequential(
            nn.Linear(hidden * 4 + self.action_features + 5, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.constant_(self.accept_linear[-1].bias, 1.)

    @classmethod
    def from_parent(cls, path):
        parent = HypergraphPolicy.load(path)
        model = cls(
            parent.action_features,
            hidden=parent.hidden,
            layers=parent.layers,
        )
        source = parent.state_dict()
        target = model.state_dict()
        copied = {
            key: value
            for key, value in source.items()
            if key in target and target[key].shape == value.shape
        }
        model.load_state_dict(copied, strict=False)
        model.metadata = dict(parent.metadata)
        model.metadata["accept_reject_migration"] = dict(
            parent_format=parent.format,
            copied_tensors=len(copied),
        )
        return model

    def binary_scores(
        self,
        graph,
        current_layout,
        candidate_layouts,
        action_features,
        block_a,
        block_b,
        state_context,
    ):
        current_nodes, current_global = self.encode(graph, [current_layout])
        candidate_nodes, candidate_global = self.encode(graph, candidate_layouts)
        features = torch.as_tensor(
            np.atleast_2d(np.asarray(action_features, dtype=np.float32)),
            dtype=torch.float32,
        )
        context = np.asarray(state_context, dtype=np.float32)
        if context.ndim == 1:
            context = context[None, :]
        context = torch.as_tensor(
            context,
            dtype=torch.float32,
        )
        a = torch.as_tensor(
            np.atleast_1d(block_a),
            dtype=torch.int64,
        ).clamp(0, graph.node_count - 1)
        b = torch.as_tensor(
            np.atleast_1d(block_b),
            dtype=torch.int64,
        ).clamp(0, graph.node_count - 1)
        rows = torch.arange(len(a))
        pair = torch.cat(
            (
                candidate_nodes[rows, a],
                candidate_nodes[rows, b],
            ),
            dim=-1,
        )
        local = torch.cat(
            (
                current_global.expand(len(a), -1),
                candidate_global,
                pair,
                features,
                context.expand(len(a), -1),
            ),
            dim=-1,
        )
        logits = self.accept_linear(local).squeeze(-1)
        value = self.value_linear(
            torch.cat((current_global, context), dim=-1)
        ).squeeze(-1)
        return logits, value

    def act_binary(
        self,
        graph,
        current_layout,
        candidate_layout,
        action_features,
        block_a,
        block_b,
        state_context,
        *,
        sample=True,
        forced_action=None,
    ):
        logits, value = self.binary_scores(
            graph,
            current_layout,
            [candidate_layout],
            action_features,
            [block_a],
            [block_b],
            state_context,
        )
        binary_logits = torch.stack((torch.zeros_like(logits[0]), logits[0]))
        distribution = torch.distributions.Categorical(logits=binary_logits)
        if forced_action is None:
            action = distribution.sample() if sample else torch.argmax(binary_logits)
        else:
            if forced_action not in (0, 1):
                raise ValueError("forced binary action must be zero or one")
            action = torch.tensor(int(forced_action))
        return (
            int(action),
            float(distribution.log_prob(action)),
            float(distribution.entropy()),
            value.squeeze(),
        )

    def accept_probability(
        self,
        graph,
        current_layout,
        candidate_layout,
        action_features,
        block_a,
        block_b,
        state_context,
    ):
        logits, _ = self.binary_scores(
            graph,
            current_layout,
            [candidate_layout],
            action_features,
            [block_a],
            [block_b],
            state_context,
        )
        return float(torch.sigmoid(logits[0]))

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise ValueError("refusing to overwrite sizing-aware policy")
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
            raise ValueError("expected sizing_aware_actor_critic/v1")
        model = cls(
            data["action_features"],
            hidden=int(data["hidden"]),
            layers=int(data["layers"]),
        )
        model.load_state_dict(data["state_dict"])
        model.metadata = dict(data["metadata"])
        model.eval()
        return model
