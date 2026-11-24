"""Minimal HyperGCN encoder for floorplan block/net/constraint relations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


STATIC_FEATURES = (
    "log_area",
    "fixed_shape",
    "preplaced",
    "boundary_left",
    "boundary_right",
    "boundary_top",
    "boundary_bottom",
    "group_size_fraction",
    "mib_size_fraction",
    "b2b_weighted_degree",
    "pin_weight",
    "pin_target_x",
    "pin_target_y",
)

DYNAMIC_FEATURES = (
    "center_x",
    "center_y",
    "width",
    "height",
    "x_from_bbox",
    "y_from_bbox",
    "touches_left",
    "touches_right",
    "touches_top",
    "touches_bottom",
)


@dataclass(frozen=True)
class HyperGraph:
    """Static incidence and node features for one floorplan problem."""

    node_to_edge: torch.Tensor
    edge_to_node: torch.Tensor
    edge_self: torch.Tensor
    node_static: np.ndarray
    hyperedges: tuple
    names: tuple

    @property
    def node_count(self):
        return int(self.node_static.shape[0])

    @classmethod
    def from_problem(cls, problem):
        n = int(problem.block_count)
        if n == 0:
            return cls(
                torch.zeros((0, 0)),
                torch.zeros((0, 0)),
                torch.zeros((0, 0)),
                np.zeros((0, len(STATIC_FEATURES))),
                (),
                tuple(range(0)),
            )
        blocks = problem.b2b_connectivity
        edges = []
        for first, second, weight in np.asarray(blocks, dtype=float):
            if weight <= 0:
                continue
            edges.append(((int(first), int(second)), float(weight)))
        flags = problem.constraints
        for group in np.unique(flags[:, 3]):
            if group <= 0:
                continue
            members = np.flatnonzero(flags[:, 3] == group).tolist()
            if len(members) > 1:
                edges.append((tuple(members), 1. + len(members) / max(1, n)))
        for group in np.unique(flags[:, 2]):
            if group <= 0:
                continue
            members = np.flatnonzero(flags[:, 2] == group).tolist()
            if len(members) > 1:
                edges.append((tuple(members), .5 + len(members) / max(1, n)))
        if not edges:
            edges = [((index,), 1.) for index in range(n)]
        incidence = np.zeros((len(edges), n), dtype=np.float64)
        edge_weight = np.ones(len(edges), dtype=np.float64)
        hyperedges = []
        for row, (members, weight) in enumerate(edges):
            if isinstance(members, int):
                members = (members,)
            members = tuple(int(value) for value in members)
            hyperedges.append(members)
            incidence[row, list(members)] = 1.
            edge_weight[row] = float(weight)
        node_degree = incidence.T @ edge_weight
        edge_degree = incidence.sum(axis=1)
        node_to_edge = incidence.T.copy()
        node_to_edge /= np.maximum(edge_degree[None, :], 1.)
        edge_to_node = incidence.copy()
        edge_to_node /= np.maximum(node_degree[None, :], 1.)
        b2b = np.asarray(problem.b2b_connectivity, dtype=float)
        pin = np.asarray(problem.p2b_connectivity, dtype=float)
        adjacency = np.zeros((n, n), dtype=np.float64)
        if len(b2b):
            np.add.at(
                adjacency,
                (b2b[:, 0].astype(int), b2b[:, 1].astype(int)),
                b2b[:, 2],
            )
            np.add.at(
                adjacency,
                (b2b[:, 1].astype(int), b2b[:, 0].astype(int)),
                b2b[:, 2],
            )
        pin_weight = np.zeros(n, dtype=np.float64)
        pin_target = np.zeros((n, 2), dtype=np.float64)
        if len(pin):
            pin_ids = pin[:, 0].astype(int)
            block_ids = pin[:, 1].astype(int)
            weights = pin[:, 2]
            np.add.at(pin_weight, block_ids, weights)
            np.add.at(
                pin_target,
                block_ids,
                np.asarray(problem.pins_pos)[pin_ids] * weights[:, None],
            )
        total_area = max(float(np.asarray(problem.area_targets).sum()), 1e-12)
        scale = float(np.sqrt(total_area))
        group_sizes = np.zeros(n, dtype=np.float64)
        mib_sizes = np.zeros(n, dtype=np.float64)
        for group in np.unique(flags[:, 3]):
            if group > 0:
                group_sizes[flags[:, 3] == group] = int((flags[:, 3] == group).sum())
        for group in np.unique(flags[:, 2]):
            if group > 0:
                mib_sizes[flags[:, 2] == group] = int((flags[:, 2] == group).sum())
        b2b_total = max(float(adjacency.sum()), 1e-12)
        pin_total = max(float(pin_weight.sum()), 1e-12)
        static = np.c_[
            np.log(np.maximum(np.asarray(problem.area_targets, dtype=float), 1e-12))
            - np.log(total_area),
            (flags[:, 0] > 0).astype(float),
            (flags[:, 1] > 0).astype(float),
            (np.asarray(flags[:, 4], dtype=int)[:, None] & np.array([1, 2, 4, 8])) > 0,
            group_sizes / max(1, n),
            mib_sizes / max(1, n),
            adjacency.sum(axis=1) / b2b_total,
            pin_weight / pin_total,
            np.divide(
                pin_target,
                np.maximum(pin_weight[:, None], 1e-12),
            ) / scale,
        ]
        if static.shape != (n, len(STATIC_FEATURES)):
            raise ValueError("unexpected static hypergraph feature width")
        return cls(
            torch.as_tensor(node_to_edge, dtype=torch.float32),
            torch.as_tensor(edge_to_node, dtype=torch.float32),
            torch.as_tensor(edge_weight, dtype=torch.float32),
            static.astype(np.float32),
            tuple(hyperedges),
            tuple(range(n)),
        )

    def dynamic_features(self, layout):
        layout = np.asarray(layout, dtype=np.float64)
        n = self.node_count
        if layout.shape != (n, 4):
            raise ValueError("layout shape does not match hypergraph")
        area = max(float(layout[:, 2:].prod(axis=1).sum()), 1e-12)
        scale = float(np.sqrt(area))
        far = layout[:, :2] + layout[:, 2:]
        low, high = layout[:, :2].min(axis=0), far.max(axis=0)
        span = np.maximum(high - low, 1e-12)
        centers = (layout[:, :2] + far) / 2.
        return np.c_[
            centers / scale,
            layout[:, 2:] / scale,
            (layout[:, :2] - low) / span,
            np.isclose(layout[:, 0], low[0]),
            np.isclose(far[:, 0], high[0]),
            np.isclose(far[:, 1], high[1]),
            np.isclose(layout[:, 1], low[1]),
        ].astype(np.float32)


class HypergraphPolicy(nn.Module):
    """HyperGCN node encoder with candidate-action actor and state critic."""

    format = "hypergraph_actor_critic/v1"

    def __init__(
        self,
        action_features,
        *,
        hidden=48,
        layers=2,
    ):
        super().__init__()
        self.action_features = int(action_features)
        self.hidden = int(hidden)
        self.layers = int(layers)
        if self.action_features < 1 or self.hidden < 8 or self.layers < 1:
            raise ValueError("invalid hypergraph policy dimensions")
        self.input = nn.Linear(len(STATIC_FEATURES) + len(DYNAMIC_FEATURES), hidden)
        self.hyper_linears = nn.ModuleList(
            [nn.Linear(hidden, hidden) for _ in range(layers)]
        )
        self.node_linears = nn.ModuleList(
            [nn.Linear(hidden, hidden) for _ in range(layers)]
        )
        self.pair_linear = nn.Linear(hidden * 3 + 5, hidden)
        self.action_linear = nn.Sequential(
            nn.Linear(hidden * 2 + self.action_features, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.value_linear = nn.Sequential(
            nn.Linear(hidden + 5, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.metadata = {}

    def encode(self, graph, layouts):
        """Encode a batch of layouts on one fixed problem graph."""
        if torch.is_tensor(layouts):
            values = layouts.float()
        else:
            dynamic = np.stack([graph.dynamic_features(layout) for layout in layouts])
            values = torch.as_tensor(dynamic, dtype=torch.float32)
        batch, nodes, _ = values.shape
        if nodes != graph.node_count:
            raise ValueError("layout batch and hypergraph node counts differ")
        static = torch.as_tensor(graph.node_static, dtype=torch.float32)
        features = static.unsqueeze(0).expand(batch, -1, -1)
        x = torch.cat((features, values), dim=-1)
        x = torch.nn.functional.silu(self.input(x))
        for edge_linear, node_linear in zip(self.hyper_linears, self.node_linears):
            edge = torch.einsum("ne,bnf->bef", graph.node_to_edge, x)
            edge = torch.nn.functional.silu(edge_linear(edge)) + edge
            nodes_out = torch.einsum("en,bef->bnf", graph.edge_to_node, edge)
            x = torch.nn.functional.silu(node_linear(nodes_out + x)) + x
        pooled = x.mean(dim=1)
        return x, pooled

    def state_value(self, graph, parent_layout, state_context):
        _, pooled = self.encode(graph, [parent_layout])
        context = torch.as_tensor(
            np.atleast_2d(np.asarray(state_context, dtype=np.float32))
        )
        return self.value_linear(torch.cat((pooled, context), dim=-1)).squeeze(-1)

    def score_actions(
        self,
        graph,
        parent_layout,
        candidate_layouts,
        action_features,
        block_a,
        block_b,
        state_context,
        *,
        return_embeddings=False,
    ):
        node_embeddings, pooled = self.encode(graph, candidate_layouts)
        action_features = torch.as_tensor(
            np.asarray(action_features, dtype=np.float32),
            dtype=torch.float32,
        )
        a = torch.as_tensor(np.asarray(block_a, dtype=np.int64))
        b = torch.as_tensor(np.asarray(block_b, dtype=np.int64))
        a = a.clamp(0, graph.node_count - 1)
        b = b.clamp(0, graph.node_count - 1)
        rows = torch.arange(len(a))
        ha, hb = node_embeddings[rows, a], node_embeddings[rows, b]
        pair = torch.cat((ha, hb, torch.abs(ha - hb)), dim=-1)
        edge_weights = graph.edge_self.detach().cpu().numpy()
        pair_rows = []
        for a_i, b_i in zip(a.tolist(), b.tolist()):
            shared = [
                edge_weights[index]
                for index, members in enumerate(graph.hyperedges)
                if a_i in members and b_i in members
            ]
            pair_rows.append(
                (
                    float(sum(shared)),
                    float(len(shared)),
                    float(a_i != b_i),
                    float(a_i < b_i),
                    float(abs(a_i - b_i)) / max(1, graph.node_count),
                )
            )
        pair = torch.cat(
            (
                pair,
                torch.as_tensor(pair_rows, dtype=torch.float32),
            ),
            dim=-1,
        )
        pair_embedding = torch.nn.functional.silu(self.pair_linear(pair))
        local = torch.cat((pooled, pair_embedding, action_features), dim=-1)
        logits = self.action_linear(local).squeeze(-1)
        if return_embeddings:
            return logits, node_embeddings, pooled
        return logits

    def act(
        self,
        graph,
        parent_layout,
        candidate_layouts,
        action_features,
        block_a,
        block_b,
        state_context,
        *,
        sample=True,
        generator=None,
    ):
        logits = self.score_actions(
            graph,
            parent_layout,
            candidate_layouts,
            action_features,
            block_a,
            block_b,
            state_context,
        )
        distribution = torch.distributions.Categorical(logits=logits)
        action = distribution.sample() if sample else torch.argmax(logits)
        value = self.state_value(graph, parent_layout, state_context)
        return int(action), float(distribution.log_prob(action)), float(distribution.entropy()), value

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise ValueError("refusing to overwrite hypergraph policy")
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
            raise ValueError("expected hypergraph_actor_critic/v1")
        model = cls(
            data["action_features"],
            hidden=int(data["hidden"]),
            layers=int(data["layers"]),
        )
        model.load_state_dict(data["state_dict"])
        model.metadata = dict(data["metadata"])
        model.eval()
        return model
