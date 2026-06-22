from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from baseline.qa_common import boundary_mask_from_ids, sequential_relabel


def build_graph_from_ids(ids: np.ndarray) -> dict[str, torch.Tensor]:
    relabeled, _ = sequential_relabel(ids)
    h, w = relabeled.shape
    n_nodes = int(relabeled.max()) + 1

    rr, cc = np.indices((h, w), dtype=np.float32)
    flat_labels = relabeled.reshape(-1)
    area = np.bincount(flat_labels, minlength=n_nodes).astype(np.float32)
    sum_r = np.bincount(flat_labels, weights=rr.reshape(-1), minlength=n_nodes).astype(np.float32)
    sum_c = np.bincount(flat_labels, weights=cc.reshape(-1), minlength=n_nodes).astype(np.float32)

    cy = sum_r / np.maximum(area, 1.0)
    cx = sum_c / np.maximum(area, 1.0)
    radius = np.sqrt(area / np.float32(math.pi))

    touches = np.zeros(n_nodes, dtype=np.float32)
    touches[relabeled[0, :]] = 1.0
    touches[relabeled[-1, :]] = 1.0
    touches[relabeled[:, 0]] = 1.0
    touches[relabeled[:, -1]] = 1.0

    edge_counter: dict[tuple[int, int], int] = {}
    for a, b in zip(relabeled[:-1, :].reshape(-1), relabeled[1:, :].reshape(-1)):
        if a != b:
            key = (int(min(a, b)), int(max(a, b)))
            edge_counter[key] = edge_counter.get(key, 0) + 1
    for a, b in zip(relabeled[:, :-1].reshape(-1), relabeled[:, 1:].reshape(-1)):
        if a != b:
            key = (int(min(a, b)), int(max(a, b)))
            edge_counter[key] = edge_counter.get(key, 0) + 1

    if edge_counter:
        src = []
        dst = []
        eattr = []
        max_shared = max(edge_counter.values())
        for (u, v), shared in edge_counter.items():
            dist = math.sqrt(float((cy[u] - cy[v]) ** 2 + (cx[u] - cx[v]) ** 2))
            attr = [shared / max_shared, dist / math.sqrt(h * h + w * w)]
            src.extend([u, v])
            dst.extend([v, u])
            eattr.extend([attr, attr])
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(eattr, dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 2), dtype=torch.float32)

    degree = np.bincount(edge_index[0].numpy(), minlength=n_nodes).astype(np.float32) if edge_index.numel() else np.zeros(n_nodes, dtype=np.float32)
    degree /= max(float(degree.max()), 1.0)

    node_feat = np.stack(
        [
            area / max(float(area.max()), 1.0),
            radius / max(float(radius.max()), 1.0),
            cy / max(float(h - 1), 1.0),
            cx / max(float(w - 1), 1.0),
            degree,
            touches,
        ],
        axis=1,
    ).astype(np.float32)

    boundary = boundary_mask_from_ids(relabeled).astype(np.float32)
    return {
        "node_feat": torch.from_numpy(node_feat),
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "label_map": torch.from_numpy(relabeled.astype(np.int64)),
        "boundary": torch.from_numpy(boundary).unsqueeze(0),
    }


class MessagePassingLayer(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.upd_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return h
        src, dst = edge_index
        msg_in = torch.cat([h[src], h[dst], edge_attr], dim=1)
        msg = self.msg_mlp(msg_in)
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)
        return h + self.upd_mlp(torch.cat([h, agg], dim=1))


class GraphQAModel(nn.Module):
    def __init__(
        self,
        node_dim: int = 6,
        edge_dim: int = 2,
        hidden_dim: int = 64,
        n_layers: int = 3,
        out_ch: int = 3,
    ) -> None:
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList([MessagePassingLayer(hidden_dim, edge_dim) for _ in range(n_layers)])
        self.decoder = nn.Sequential(
            nn.Conv2d(hidden_dim + 3, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, out_ch, 1),
        )

    def forward(self, graph: dict[str, torch.Tensor], current_channels: torch.Tensor) -> torch.Tensor:
        node_feat = graph["node_feat"]
        edge_index = graph["edge_index"]
        edge_attr = graph["edge_attr"]
        label_map = graph["label_map"]

        h = self.node_encoder(node_feat)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)

        pix = h[label_map].permute(2, 0, 1).unsqueeze(0)
        x = torch.cat([pix, current_channels], dim=1)
        out = self.decoder(x)
        boundary = torch.sigmoid(out[:, :1])
        continuous = torch.sigmoid(out[:, 1:])
        return torch.cat([boundary, continuous], dim=1)
