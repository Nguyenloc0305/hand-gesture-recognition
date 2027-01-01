"""Controlled P12 fusion head; architecture intentionally matches P10."""

from __future__ import annotations

import torch
from torch import nn


class GestureFeatureFusionModelV2(nn.Module):
    def __init__(self, cnn_dim: int = 6, geometry_dim: int = 15, hidden_dim: int = 64,
                 num_classes: int = 6, dropout: float = 0.20) -> None:
        super().__init__()
        if min(cnn_dim, geometry_dim, hidden_dim, num_classes) <= 0 or not 0 <= dropout < 1:
            raise ValueError("Invalid V2 fusion dimensions/dropout.")
        self.cnn_dim, self.geometry_dim = int(cnn_dim), int(geometry_dim)
        self.head = nn.Sequential(
            nn.Linear(cnn_dim+geometry_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, cnn_logits: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        if cnn_logits.ndim != 2 or cnn_logits.shape[1] != self.cnn_dim:
            raise ValueError(f"cnn_logits must be [B,{self.cnn_dim}].")
        if geometry.ndim != 2 or geometry.shape[1] != self.geometry_dim:
            raise ValueError(f"geometry must be [B,{self.geometry_dim}].")
        if cnn_logits.shape[0] != geometry.shape[0]:
            raise ValueError("CNN/geometry batch sizes differ.")
        return self.head(torch.cat((cnn_logits, geometry), dim=1))

