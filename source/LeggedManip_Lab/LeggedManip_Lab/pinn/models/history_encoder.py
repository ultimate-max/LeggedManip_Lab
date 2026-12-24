"""GRU encoder for payload dynamics history."""

from __future__ import annotations

import torch
import torch.nn as nn


class HistoryEncoder(nn.Module):
    """Encode a dynamics observation history into a latent vector."""

    def __init__(
        self,
        obs_dim: int = 73,
        hidden_dim: int = 128,
        num_layers: int = 1,
        latent_dim: int = 32,
    ) -> None:
        super().__init__()
        self.encoder = nn.GRU(
            input_size=obs_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.latent = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, latent_dim),
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        _, hidden = self.encoder(history)
        return self.latent(hidden[-1])
