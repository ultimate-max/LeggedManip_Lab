"""Linear payload wrench regressor for the Pinocchio 10-vector."""

from __future__ import annotations

import torch

from LeggedManip_Lab.pinn.physics.spatial_inertia import skew


def inertia_vector_map(vector: torch.Tensor) -> torch.Tensor:
    """Map ``I_vec = [Ixx, Ixy, Iyy, Ixz, Iyz, Izz]`` to the linear action ``I v``."""
    vx, vy, vz = vector.unbind(dim=-1)
    zeros = torch.zeros_like(vx)
    row0 = torch.stack([vx, vy, zeros, vz, zeros, zeros], dim=-1)
    row1 = torch.stack([zeros, vx, vy, zeros, vz, zeros], dim=-1)
    row2 = torch.stack([zeros, zeros, zeros, vx, vy, vz], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def payload_regressor(
    linear_acc: torch.Tensor,
    angular_vel: torch.Tensor,
    angular_acc: torch.Tensor,
    gravity: torch.Tensor,
) -> torch.Tensor:
    """Return ``Y`` such that ``Y @ pi = [F; tau_origin]``.

    ``pi`` is the Pinocchio 10-vector
    ``[m, m c_x, m c_y, m c_z, I_xx, I_xy, I_yy, I_xz, I_yz, I_zz]`` with inertia
    expressed at the end-effector origin. All motion quantities are in the EE frame.
    """
    gravity_acc = linear_acc - gravity
    omega_skew = skew(angular_vel)
    alpha_skew = skew(angular_acc)
    force_mass = gravity_acc.unsqueeze(-1)
    force_moment = alpha_skew + omega_skew @ omega_skew
    force_inertia = linear_acc.new_zeros(linear_acc.shape[:-1] + (3, 6))
    force_block = torch.cat([force_mass, force_moment, force_inertia], dim=-1)

    torque_mass = linear_acc.new_zeros(linear_acc.shape[:-1] + (3, 1))
    torque_moment = -skew(gravity_acc)
    torque_inertia = inertia_vector_map(angular_acc) + omega_skew @ inertia_vector_map(angular_vel)
    torque_block = torch.cat([torque_mass, torque_moment, torque_inertia], dim=-1)
    return torch.cat([force_block, torque_block], dim=-2)


def wrench_from_regressor(regressor: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
    return torch.matmul(regressor, params.unsqueeze(-1)).squeeze(-1)
