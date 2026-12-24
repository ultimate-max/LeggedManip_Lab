"""MLP decoder from dynamics latent to unconstrained payload parameters."""

from __future__ import annotations

import torch
import torch.nn as nn


class ParameterDecoder(nn.Module):
    """Decode a latent vector into 10 unconstrained inertial parameters."""

    def __init__(self, latent_dim: int = 32, hidden_dims: tuple[int, int] = (64, 64), output_dim: int = 10) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = latent_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(in_dim, hidden_dim), nn.SiLU()])
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, output_dim))
        self.decoder = nn.Sequential(*layers)
        last = self.decoder[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        # Start near a light payload with a compact inertia.
        last.bias.data[4] = -2.0
        last.bias.data[6] = -2.0
        last.bias.data[9] = -2.0

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)
