"""Normalization helpers for payload parameters."""

from __future__ import annotations

import torch


def normalize_payload_params(
    params: torch.Tensor,
    mass_max: float = 3.0,
    com_max: float = 0.1,
    inertia_scale: float = 0.05,
) -> torch.Tensor:
    """Scale the Pinocchio 10-vector into a numerically convenient range."""
    scales = params.new_tensor(
        [
            mass_max,
            mass_max * com_max,
            mass_max * com_max,
            mass_max * com_max,
            inertia_scale,
            inertia_scale,
            inertia_scale,
            inertia_scale,
            inertia_scale,
            inertia_scale,
        ]
    )
    return params / scales.clamp_min(1.0e-6)
