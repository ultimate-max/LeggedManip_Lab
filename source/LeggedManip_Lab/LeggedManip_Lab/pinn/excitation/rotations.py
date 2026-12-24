"""Batched rotation helpers for excitation trajectories. Quaternion order is wxyz."""

from __future__ import annotations

import torch


def quat_normalize(quat: torch.Tensor) -> torch.Tensor:
    return quat / quat.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)


def quat_conjugate(quat: torch.Tensor) -> torch.Tensor:
    return torch.cat([quat[..., :1], -quat[..., 1:]], dim=-1)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_from_euler_xyz(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    half_roll = 0.5 * roll
    half_pitch = 0.5 * pitch
    half_yaw = 0.5 * yaw
    cr, sr = torch.cos(half_roll), torch.sin(half_roll)
    cp, sp = torch.cos(half_pitch), torch.sin(half_pitch)
    cy, sy = torch.cos(half_yaw), torch.sin(half_yaw)
    return quat_normalize(
        torch.stack(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dim=-1,
        )
    )


def quat_from_rotvec(rotvec: torch.Tensor) -> torch.Tensor:
    angle = rotvec.norm(dim=-1, keepdim=True)
    half = 0.5 * angle
    scale = torch.where(angle > 1.0e-8, torch.sin(half) / angle.clamp_min(1.0e-8), 0.5 - angle * angle / 48.0)
    return quat_normalize(torch.cat([torch.cos(half), rotvec * scale], dim=-1))


def quat_to_rotvec(quat: torch.Tensor) -> torch.Tensor:
    quat = quat_normalize(quat)
    quat = torch.where(quat[..., :1] < 0.0, -quat, quat)
    xyz = quat[..., 1:]
    xyz_norm = xyz.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(xyz_norm, quat[..., :1].clamp_min(1.0e-8))
    scale = torch.where(xyz_norm > 1.0e-8, angle / xyz_norm.clamp_min(1.0e-8), 2.0 * torch.ones_like(xyz_norm))
    return xyz * scale


def slerp(q0: torch.Tensor, q1: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    tau = tau.reshape(tau.shape + (1,) * (q0.ndim - tau.ndim))
    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    q1 = torch.where(dot < 0.0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta).clamp_min(1.0e-8)
    near = dot > 0.9995
    w0 = torch.sin((1.0 - tau) * theta) / sin_theta
    w1 = torch.sin(tau * theta) / sin_theta
    blended = w0 * q0 + w1 * q1
    linear = (1.0 - tau) * q0 + tau * q1
    return quat_normalize(torch.where(near, linear, blended))


def quintic_blend(tau: torch.Tensor) -> torch.Tensor:
    tau = tau.clamp(0.0, 1.0)
    return tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau))
