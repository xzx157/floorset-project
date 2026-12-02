"""Query-key attention over the complete legal ECBL action set."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.hypergraph import (
    DYNAMIC_FEATURES,
    STATIC_FEATURES,
    HyperGraph,
)

from .cbl import CBL_ACTION_FEATURES, CBL_FEATURES, cbl_action_features, cbl_node_features


class ActionAttentionPolicy(nn.Module):
    format = "ecbl_action_attention/v1"

    def __init__(self, action_features, *, hidden=48, layers=2):
        super().__init__()
        self.action_features = int(action_features)
        self.hidden = int(hidden)
        self.layers = int(layers)
        if self.action_features < 1 or self.hidden < 8 or self.layers < 1:
            raise ValueError("invalid action-attention dimensions")
        input_dim = len(STATIC_FEATURES) + len(DYNAMIC_FEATURES) + len(CBL_FEATURES)
        self.input = nn.Linear(input_dim, hidden)
        self.hyper_linears = nn.ModuleList(
            [nn.Linear(hidden, hidden) for _ in range(layers)]
        )
        self.node_linears = nn.ModuleList(
            [nn.Linear(hidden, hidden) for _ in range(layers)]
        )
        self.node_norm = nn.LayerNorm(hidden)
        self.global_norm = nn.LayerNorm(hidden)
        self.action_proj = nn.Sequential(
            nn.Linear(
                self.action_features + len(CBL_ACTION_FEATURES) + hidden * 2,
                hidden,
            ),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.query_proj = nn.Sequential(
            nn.Linear(hidden + 5, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.logit_scale = nn.Parameter(torch.tensor(2.0))
        self.value_head = nn.Sequential(
            nn.Linear(hidden + 5, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.metadata = {}

    @classmethod
    def from_parent(cls, path):
        from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.hypergraph import (
            HypergraphPolicy,
        )

        parent = HypergraphPolicy.load(path)
        model = cls(parent.action_features, hidden=parent.hidden, layers=parent.layers)
        source = parent.state_dict()
        target = model.state_dict()
        copied = {}
        for key, value in source.items():
            if key in target and target[key].shape == value.shape:
                copied[key] = value
        for key, value in parent.value_linear.state_dict().items():
            target_key = f"value_head.{key}"
            if (
                target_key in target
                and target[target_key].shape == value.shape
            ):
                copied[target_key] = value
        model.load_state_dict(copied, strict=False)
        model.metadata = dict(parent.metadata)
        model.metadata["action_attention_migration"] = dict(
            copied_tensors=len(copied),
            parent_format=parent.format,
        )
        return model

    def encode(self, graph, problem, layouts, topologies):
        if len(layouts) != len(topologies):
            raise ValueError("layouts and topologies must have equal length")
        if not layouts:
            raise ValueError("at least one layout is required")
        dynamic = np.stack([graph.dynamic_features(layout) for layout in layouts])
        cbl = np.stack(
            [cbl_node_features(topology, problem) for topology in topologies]
        )
        values = torch.as_tensor(dynamic, dtype=torch.float32)
        cbl_values = torch.as_tensor(cbl, dtype=torch.float32)
        static = torch.as_tensor(graph.node_static, dtype=torch.float32)
        static = static.unsqueeze(0).expand(len(layouts), -1, -1)
        x = torch.cat((static, values, cbl_values), dim=-1)
        x = torch.nn.functional.silu(self.input(x))
        for edge_linear, node_linear in zip(self.hyper_linears, self.node_linears):
            edge = torch.einsum("ne,bnf->bef", graph.node_to_edge, x)
            edge = torch.nn.functional.silu(edge_linear(edge)) + edge
            nodes_out = torch.einsum("en,bef->bnf", graph.edge_to_node, edge)
            x = self.node_norm(torch.nn.functional.silu(node_linear(nodes_out + x)) + x)
        pooled = self.global_norm(x.mean(dim=1))
        return x, pooled

    def score_actions(
        self,
        graph,
        problem,
        current_layout,
        current_topology,
        candidate_layouts,
        candidate_topologies,
        action_features,
        block_a,
        block_b,
        state_context,
    ):
        if graph.node_count < 1:
            raise ValueError("action attention requires a non-empty problem graph")
        if len(candidate_layouts) != len(candidate_topologies):
            raise ValueError("candidate layouts and topologies must align")
        if not candidate_layouts:
            raise ValueError("at least one candidate action is required")
        features_np = np.asarray(action_features, dtype=np.float32)
        if features_np.shape != (len(candidate_layouts), self.action_features):
            raise ValueError(
                f"unexpected action feature shape {features_np.shape}; "
                f"expected {(len(candidate_layouts), self.action_features)}"
            )
        block_a = np.atleast_1d(block_a).astype(np.int64, copy=False)
        block_b = np.atleast_1d(block_b).astype(np.int64, copy=False)
        if (
            len(block_a) != len(candidate_layouts)
            or len(block_b) != len(candidate_layouts)
        ):
            raise ValueError("one affected block pair is required per candidate")
        current_nodes, current_global = self.encode(
            graph,
            problem,
            [current_layout],
            [current_topology],
        )
        candidate_nodes, _ = self.encode(
            graph,
            problem,
            candidate_layouts,
            candidate_topologies,
        )
        features = torch.as_tensor(features_np, dtype=torch.float32)
        cbl_actions = np.asarray(
            [
                cbl_action_features(topology, problem, [a], [b])[0]
                for topology, a, b in zip(
                    candidate_topologies,
                    block_a.tolist(),
                    block_b.tolist(),
                )
            ],
            dtype=np.float32,
        )
        context = np.asarray(state_context, dtype=np.float32)
        if context.ndim == 1:
            context = context[None, :]
        context = torch.as_tensor(context, dtype=torch.float32)
        a = torch.as_tensor(block_a, dtype=torch.int64).clamp(0, graph.node_count - 1)
        b = torch.as_tensor(block_b, dtype=torch.int64).clamp(0, graph.node_count - 1)
        rows = torch.arange(len(a))
        keys = self.action_proj(
            torch.cat(
                (
                    candidate_nodes[rows, a],
                    candidate_nodes[rows, b],
                    features,
                    torch.as_tensor(cbl_actions, dtype=torch.float32),
                ),
                dim=-1,
            )
        )
        query = self.query_proj(torch.cat((current_global, context), dim=-1))
        keys = torch.nn.functional.normalize(keys, dim=-1)
        query = torch.nn.functional.normalize(query, dim=-1)
        scale = self.logit_scale.clamp(.5, 5.)
        logits = scale * (keys * query).sum(dim=-1)
        value = self.value_head(
            torch.cat((current_global, context), dim=-1)
        ).squeeze(-1)
        return logits, value

    def act(
        self,
        graph,
        problem,
        current_layout,
        current_topology,
        candidate_layouts,
        candidate_topologies,
        action_features,
        block_a,
        block_b,
        state_context,
        *,
        sample=True,
    ):
        logits, value = self.score_actions(
            graph,
            problem,
            current_layout,
            current_topology,
            candidate_layouts,
            candidate_topologies,
            action_features,
            block_a,
            block_b,
            state_context,
        )
        distribution = torch.distributions.Categorical(logits=logits)
        action = distribution.sample() if sample else torch.argmax(logits)
        return (
            int(action),
            float(distribution.log_prob(action)),
            float(distribution.entropy()),
            value.squeeze(),
        )

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise ValueError("refusing to overwrite action-attention policy")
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
            raise ValueError("expected ecbl_action_attention/v1")
        model = cls(
            data["action_features"],
            hidden=int(data["hidden"]),
            layers=int(data["layers"]),
        )
        model.load_state_dict(data["state_dict"])
        model.metadata = dict(data["metadata"])
        model.eval()
        return model
