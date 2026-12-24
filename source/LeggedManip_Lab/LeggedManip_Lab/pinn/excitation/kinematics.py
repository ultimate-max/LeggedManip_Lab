"""Finite-difference EE kinematics used to score commanded trajectories."""

from __future__ import annotations

import torch

from .rotations import quat_conjugate, quat_mul, quat_to_rotvec


def _diff(values: torch.Tensor, dt: float) -> torch.Tensor:
    delta = torch.zeros_like(values)
    delta[1:] = (values[1:] - values[:-1]) / dt
    delta[0] = delta[1] if values.shape[0] > 1 else delta[0]
    return delta


def ee_motion_from_pose(
    position: torch.Tensor,
    quaternion: torch.Tensor,
    dt: float,
    gravity_w: tuple[float, float, float] = (0.0, 0.0, -9.81),
) -> torch.Tensor:
    """Approximate ``[a_O, omega, alpha, gravity]`` from a commanded pose sequence.

    This is a command-space proxy. Identification metrics used for PINN training
    should be recomputed from realized simulator motion.
    """
    lin_vel = _diff(position, dt)
    lin_acc = _diff(lin_vel, dt)
    quat_rel = quat_mul(quaternion[1:], quat_conjugate(quaternion[:-1]))
    rotvec = quat_to_rotvec(quat_rel)
    omega = torch.zeros(position.shape[0], 3, device=position.device, dtype=position.dtype)
    if position.shape[0] > 1:
        omega[1:] = rotvec / dt
        omega[0] = omega[1]
    alpha = _diff(omega, dt)
    gravity = position.new_tensor(gravity_w).expand_as(position)
    # Commanded poses are generated in the arm frame; rotate gravity by the EE quaternion inverse.
    qw, qx, qy, qz = quaternion.unbind(dim=-1)
    # quat_apply_inverse for wxyz
    t = 2.0 * torch.stack(
        [
            qy * gravity[:, 2] - qz * gravity[:, 1],
            qz * gravity[:, 0] - qx * gravity[:, 2],
            qx * gravity[:, 1] - qy * gravity[:, 0],
        ],
        dim=-1,
    )
    gravity_b = gravity - qw.unsqueeze(-1) * t + torch.stack(
        [
            qy * t[:, 2] - qz * t[:, 1],
            qz * t[:, 0] - qx * t[:, 2],
            qx * t[:, 1] - qy * t[:, 0],
        ],
        dim=-1,
    )
    return torch.cat([lin_acc, omega, alpha, gravity_b], dim=-1)
