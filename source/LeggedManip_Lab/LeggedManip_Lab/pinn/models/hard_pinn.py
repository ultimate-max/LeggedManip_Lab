"""Hard-constrained payload identification network."""

from __future__ import annotations

import torch
import torch.nn as nn

from LeggedManip_Lab.pinn.physics.inertia_constraints import hard_constrain_payload_params

from .history_encoder import HistoryEncoder
from .parameter_decoder import ParameterDecoder


class HardPinn(nn.Module):
    """Identify physically consistent payload inertial parameters from history."""

    def __init__(
        self,
        obs_dim: int = 73,
        hidden_dim: int = 128,
        num_layers: int = 1,
        latent_dim: int = 32,
        decoder_hidden_dims: tuple[int, int] = (64, 64),
        mass_max: float = 3.0,
        com_max: tuple[float, float, float] = (0.1, 0.1, 0.1),
        inertia_eps: float = 1.0e-6,
    ) -> None:
        super().__init__()
        self.mass_max = mass_max
        self.com_max = com_max
        self.inertia_eps = inertia_eps
        self.encoder = HistoryEncoder(obs_dim, hidden_dim, num_layers, latent_dim)
        self.decoder = ParameterDecoder(latent_dim, decoder_hidden_dims, 10)

    def forward(self, history: torch.Tensor) -> dict[str, torch.Tensor]:
        latent = self.encoder(history)
        raw = self.decoder(latent)
        constrained = hard_constrain_payload_params(
            raw,
            mass_max=self.mass_max,
            com_max=self.com_max,
            eps=self.inertia_eps,
        )
        constrained["raw"] = raw
        constrained["latent"] = latent
        return constrained

    def predict_params(self, history: torch.Tensor) -> torch.Tensor:
        return self.forward(history)["params"]
