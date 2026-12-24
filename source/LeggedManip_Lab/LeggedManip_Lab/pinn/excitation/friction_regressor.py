"""Arm friction regressor used to separate inertial and dissipative effects."""

from __future__ import annotations

import torch


def arm_friction_regressor(joint_vel: torch.Tensor, coulomb_eps: float = 0.05) -> torch.Tensor:
    """Return ``Y_f`` for viscous and Coulomb friction on the six Z1 joints.

    The stacked parameter vector is ``[b_1..b_6, c_1..c_6]``. Coulomb friction
    uses ``tanh(qdot / eps)`` so the map stays smooth around zero velocity.
    """
    viscous = torch.diag_embed(joint_vel)
    coulomb = torch.diag_embed(torch.tanh(joint_vel / max(coulomb_eps, 1.0e-6)))
    return torch.cat([viscous, coulomb], dim=-1)


def stacked_payload_friction_regressor(
    payload_arm_regressor: torch.Tensor,
    friction_regressor: torch.Tensor,
) -> torch.Tensor:
    """Concatenate arm payload and friction regressors along the parameter axis."""
    return torch.cat([payload_arm_regressor, friction_regressor], dim=-1)
