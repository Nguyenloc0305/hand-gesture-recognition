"""Late-fusion head cho 6 CNN logits và 15 geometric features."""

from __future__ import annotations

import torch
from torch import nn


class GestureFeatureFusionModel(nn.Module):
    def __init__(
        self,
        cnn_dim: int = 6,
        geometry_dim: int = 15,
        hidden_dim: int = 64,
        num_classes: int = 6,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        if min(cnn_dim, geometry_dim, hidden_dim, num_classes) <= 0:
            raise ValueError("Các fusion dimension phải > 0.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout phải trong [0,1).")
        self.cnn_dim = int(cnn_dim)
        self.geometry_dim = int(geometry_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.head = nn.Sequential(
            nn.Linear(self.cnn_dim + self.geometry_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.num_classes),
        )

    def forward(self, cnn_logits: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        if cnn_logits.ndim != 2 or cnn_logits.shape[1] != self.cnn_dim:
            raise ValueError(f"cnn_logits phải [B,{self.cnn_dim}], nhận {tuple(cnn_logits.shape)}.")
        if geometry.ndim != 2 or geometry.shape[1] != self.geometry_dim:
            raise ValueError(f"geometry phải [B,{self.geometry_dim}], nhận {tuple(geometry.shape)}.")
        if cnn_logits.shape[0] != geometry.shape[0]:
            raise ValueError("CNN logits và geometry phải có cùng batch size.")
        return self.head(torch.cat((cnn_logits, geometry), dim=1))

