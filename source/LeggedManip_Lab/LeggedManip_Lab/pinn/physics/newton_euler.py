"""Batched Newton-Euler payload dynamics in the end-effector frame."""

from __future__ import annotations

import torch


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.linalg.cross(a, b, dim=-1)


def _matvec(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    return torch.matmul(matrix, vector.unsqueeze(-1)).squeeze(-1)


def payload_wrench(
    mass: torch.Tensor,
    com: torch.Tensor,
    inertia: torch.Tensor,
    linear_acc: torch.Tensor,
    angular_vel: torch.Tensor,
    angular_acc: torch.Tensor,
    gravity: torch.Tensor,
) -> torch.Tensor:
    """Compute the 6-D payload wrench expressed in the end-effector frame.

    Args:
        mass: Payload mass, shape ``[..., 1]``.
        com: Payload COM in the end-effector frame, shape ``[..., 3]``.
        inertia: Payload inertia about its COM, shape ``[..., 3, 3]``.
        linear_acc: End-effector origin linear acceleration, shape ``[..., 3]``.
        angular_vel: End-effector angular velocity, shape ``[..., 3]``.
        angular_acc: End-effector angular acceleration, shape ``[..., 3]``.
        gravity: Gravity vector in the end-effector frame, shape ``[..., 3]``.
    """
    com_acc = linear_acc + _cross(angular_acc, com) + _cross(angular_vel, _cross(angular_vel, com))
    force = mass * (com_acc - gravity)
    torque = _matvec(inertia, angular_acc) + _cross(angular_vel, _matvec(inertia, angular_vel)) + _cross(com, force)
    return torch.cat([force, torque], dim=-1)


def origin_acceleration_from_com(
    com_acc: torch.Tensor,
    angular_vel: torch.Tensor,
    angular_acc: torch.Tensor,
    com: torch.Tensor,
) -> torch.Tensor:
    """Convert COM linear acceleration to the body-origin acceleration."""
    return com_acc - _cross(angular_acc, com) - _cross(angular_vel, _cross(angular_vel, com))
