"""Spatial inertia helpers used by payload randomization and constraints."""

from __future__ import annotations

import torch


def skew(vector: torch.Tensor) -> torch.Tensor:
    """Return the skew-symmetric matrix of a batch of 3-vectors."""
    zeros = torch.zeros_like(vector[..., 0])
    x, y, z = vector.unbind(dim=-1)
    row0 = torch.stack([zeros, -z, y], dim=-1)
    row1 = torch.stack([z, zeros, -x], dim=-1)
    row2 = torch.stack([-y, x, zeros], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def parallel_axis_shift(mass: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Inertia contribution of a point mass about a frame shifted by ``offset``."""
    eye = torch.eye(3, device=offset.device, dtype=offset.dtype).expand(offset.shape[:-1] + (3, 3))
    offset_sq = (offset * offset).sum(dim=-1, keepdim=True).unsqueeze(-1)
    outer = offset.unsqueeze(-1) * offset.unsqueeze(-2)
    mass = mass.reshape(mass.shape + (1, 1)) if mass.ndim == offset.ndim - 1 else mass
    while mass.ndim < outer.ndim:
        mass = mass.unsqueeze(-1)
    return mass * (offset_sq * eye - outer)


def inertia_about_point(inertia_com: torch.Tensor, mass: torch.Tensor, com: torch.Tensor) -> torch.Tensor:
    """Shift a COM inertia tensor to a frame origin using the parallel-axis theorem."""
    return inertia_com + parallel_axis_shift(mass, com)


def rotate_inertia(rotation: torch.Tensor, inertia: torch.Tensor) -> torch.Tensor:
    """Rotate an inertia tensor by ``R I R^T``."""
    return rotation @ inertia @ rotation.transpose(-1, -2)


def inertia_matrix_to_vector(inertia: torch.Tensor) -> torch.Tensor:
    """Pack a 3x3 inertia matrix into PhysX / row-major 9-vector order."""
    return inertia.reshape(inertia.shape[:-2] + (9,))


def inertia_vector_to_matrix(inertia: torch.Tensor) -> torch.Tensor:
    """Unpack a 9-vector inertia into a 3x3 matrix."""
    return inertia.reshape(inertia.shape[:-1] + (3, 3))
