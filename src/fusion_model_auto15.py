"""Controlled P14 fusion head: six frozen CNN logits plus selected AUTO15."""

from __future__ import annotations

import torch
from torch import nn


class GestureFeatureFusionAuto15(nn.Module):
    def __init__(self, cnn_dim: int = 6, geometry_dim: int = 15,
                 hidden_dim: int = 64, num_classes: int = 6,
                 dropout: float = 0.20) -> None:
        super().__init__()
        self.cnn_dim, self.geometry_dim = int(cnn_dim), int(geometry_dim)
        self.hidden_dim, self.num_classes = int(hidden_dim), int(num_classes)
        self.head = nn.Sequential(
            nn.Linear(self.cnn_dim + self.geometry_dim, self.hidden_dim),
            nn.ReLU(), nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.num_classes),
        )

    def forward(self, cnn_logits: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        if cnn_logits.ndim != 2 or cnn_logits.shape[1] != self.cnn_dim:
            raise ValueError(f"cnn_logits must be [B,{self.cnn_dim}].")
        if geometry.ndim != 2 or geometry.shape[1] != self.geometry_dim:
            raise ValueError(f"geometry must be [B,{self.geometry_dim}].")
        if cnn_logits.shape[0] != geometry.shape[0]:
            raise ValueError("Batch dimensions differ.")
        return self.head(torch.cat((cnn_logits, geometry), dim=1))
