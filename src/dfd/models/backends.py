"""Small classifiers trained on cached SSL embeddings. They train in minutes on a CPU.

Input is [batch, n_layers, dim]. Three back-ends:
  logreg      - logistic regression on one layer (scikit-learn)
  mlp         - two-layer MLP on one layer
  layer_attn  - learns a softmax weighting over all cached layers, then an MLP
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MLPHead(nn.Module):
    def __init__(self, dim: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, hidden // 2), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden // 2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class LayerAttnHead(nn.Module):
    """Weighted sum of layers with learned weights (as in SUPERB), followed by an MLP."""

    def __init__(self, n_layers: int, dim: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.head = MLPHead(dim, hidden, dropout)

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits, dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [batch, n_layers, dim]
        mixed = (self.norm(x) * self.layer_weights()[None, :, None]).sum(dim=1)
        return self.head(mixed)


def build_head(kind: str, n_layers: int, dim: int, hidden: int = 256, dropout: float = 0.2) -> nn.Module:
    if kind == "mlp":
        return MLPHead(dim, hidden, dropout)
    if kind == "layer_attn":
        return LayerAttnHead(n_layers, dim, hidden, dropout)
    raise ValueError(f"unknown torch back-end {kind}")
