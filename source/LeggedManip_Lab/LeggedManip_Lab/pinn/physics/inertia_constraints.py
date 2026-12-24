"""Hard physical constraints for 10-D payload inertial parameters."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .spatial_inertia import inertia_about_point


def inertia_to_pinocchio(mass: torch.Tensor, com: torch.Tensor, inertia_com: torch.Tensor) -> torch.Tensor:
    """Pack mass, COM and COM inertia into the Pinocchio 10-vector.

    Order: ``[m, m c_x, m c_y, m c_z, I_xx, I_xy, I_yy, I_xz, I_yz, I_zz]``.
    The inertia terms are expressed at the body origin.
    """
    inertia_origin = inertia_about_point(inertia_com, mass.squeeze(-1), com)
    first_moment = mass * com
    packed = torch.stack(
        [
            inertia_origin[..., 0, 0],
            inertia_origin[..., 0, 1],
            inertia_origin[..., 1, 1],
            inertia_origin[..., 0, 2],
            inertia_origin[..., 1, 2],
            inertia_origin[..., 2, 2],
        ],
        dim=-1,
    )
    return torch.cat([mass, first_moment, packed], dim=-1)


def pinocchio_to_inertia(params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack a Pinocchio 10-vector into mass, COM and COM inertia."""
    mass = params[..., 0:1]
    safe_mass = mass.clamp_min(1.0e-8)
    com = params[..., 1:4] / safe_mass
    inertia_origin = torch.zeros(params.shape[:-1] + (3, 3), device=params.device, dtype=params.dtype)
    inertia_origin[..., 0, 0] = params[..., 4]
    inertia_origin[..., 0, 1] = inertia_origin[..., 1, 0] = params[..., 5]
    inertia_origin[..., 1, 1] = params[..., 6]
    inertia_origin[..., 0, 2] = inertia_origin[..., 2, 0] = params[..., 7]
    inertia_origin[..., 1, 2] = inertia_origin[..., 2, 1] = params[..., 8]
    inertia_origin[..., 2, 2] = params[..., 9]
    inertia_com = inertia_origin - _parallel_from_com(mass.squeeze(-1), com)
    return mass, com, inertia_com


def _parallel_from_com(mass: torch.Tensor, com: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(3, device=com.device, dtype=com.dtype).expand(com.shape[:-1] + (3, 3))
    com_sq = (com * com).sum(dim=-1, keepdim=True).unsqueeze(-1)
    outer = com.unsqueeze(-1) * com.unsqueeze(-2)
    mass = mass.reshape(mass.shape + (1, 1))
    return mass * (com_sq * eye - outer)


def _cholesky_factor(raw: torch.Tensor, eps: float) -> torch.Tensor:
    """Build a lower-triangular factor with positive diagonal entries."""
    lower = torch.zeros(raw.shape[:-1] + (3, 3), device=raw.device, dtype=raw.dtype)
    lower[..., 0, 0] = F.softplus(raw[..., 0]) + eps
    lower[..., 1, 0] = raw[..., 1]
    lower[..., 1, 1] = F.softplus(raw[..., 2]) + eps
    lower[..., 2, 0] = raw[..., 3]
    lower[..., 2, 1] = raw[..., 4]
    lower[..., 2, 2] = F.softplus(raw[..., 5]) + eps
    return lower


def hard_constrain_payload_params(
    raw: torch.Tensor,
    mass_max: float = 3.0,
    com_max: torch.Tensor | list[float] | tuple[float, float, float] = (0.1, 0.1, 0.1),
    eps: float = 1.0e-6,
) -> dict[str, torch.Tensor]:
    """Map unconstrained decoder outputs onto physically consistent payload parameters."""
    if not torch.is_tensor(com_max):
        com_max = torch.tensor(com_max, device=raw.device, dtype=raw.dtype)
    else:
        com_max = com_max.to(device=raw.device, dtype=raw.dtype)

    mass = mass_max * torch.sigmoid(raw[..., 0:1])
    com = com_max * torch.tanh(raw[..., 1:4])
    lower = _cholesky_factor(raw[..., 4:10], eps=eps)
    sigma = mass.unsqueeze(-1) * (lower @ lower.transpose(-1, -2))
    trace = sigma.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    eye = torch.eye(3, device=raw.device, dtype=raw.dtype).expand(raw.shape[:-1] + (3, 3))
    inertia_com = trace[..., None, None] * eye - sigma
    inertia_origin = inertia_about_point(inertia_com, mass.squeeze(-1), com)
    params = inertia_to_pinocchio(mass, com, inertia_com)
    return {
        "mass": mass,
        "com": com,
        "inertia_com": inertia_com,
        "inertia_origin": inertia_origin,
        "params": params,
        "sigma": sigma,
        "lower": lower,
    }


def pseudo_inertia_matrix(mass: torch.Tensor, com: torch.Tensor, inertia_origin: torch.Tensor) -> torch.Tensor:
    """Construct the 4x4 pseudo-inertia matrix at the body origin."""
    sigma = 0.5 * inertia_origin.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)[..., None] * torch.eye(
        3, device=mass.device, dtype=mass.dtype
    ) - inertia_origin
    first_moment = mass * com
    top = torch.cat([sigma, first_moment.unsqueeze(-1)], dim=-1)
    bottom = torch.cat([first_moment.unsqueeze(-2), mass.unsqueeze(-1)], dim=-1)
    return torch.cat([top, bottom], dim=-2)


def triangle_inequality_violation(inertia_com: torch.Tensor) -> torch.Tensor:
    """Return positive values when principal moments violate the triangle inequality."""
    eigvals = torch.linalg.eigvalsh(inertia_com).clamp_min(0.0)
    i1, i2, i3 = eigvals.unbind(dim=-1)
    v1 = (i2 + i3 - i1).clamp_max(0.0).abs()
    v2 = (i1 + i3 - i2).clamp_max(0.0).abs()
    v3 = (i1 + i2 - i3).clamp_max(0.0).abs()
    return v1 + v2 + v3
