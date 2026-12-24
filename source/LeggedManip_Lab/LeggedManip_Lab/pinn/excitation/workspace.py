"""B2-Z1 command workspace used by excitation generators."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ExcitationWorkspace:
    """Axis-aligned EE pose limits in the arm mounting frame."""

    pos_x: tuple[float, float] = (0.50, 0.85)
    pos_y: tuple[float, float] = (-0.35, 0.35)
    pos_z: tuple[float, float] = (-0.20, 0.50)
    roll: tuple[float, float] = (-0.60, 0.60)
    pitch: tuple[float, float] = (-0.50, 0.50)
    yaw: tuple[float, float] = (-0.60, 0.60)
    lin_vel_x: tuple[float, float] = (-0.40, 0.40)
    lin_vel_y: tuple[float, float] = (-0.30, 0.30)
    ang_vel_z: tuple[float, float] = (-0.40, 0.40)

    @property
    def center_pos(self) -> tuple[float, float, float]:
        return (
            0.5 * (self.pos_x[0] + self.pos_x[1]),
            0.5 * (self.pos_y[0] + self.pos_y[1]),
            0.15,
        )

    def clamp_position(self, pos: torch.Tensor) -> torch.Tensor:
        low = pos.new_tensor([self.pos_x[0], self.pos_y[0], self.pos_z[0]])
        high = pos.new_tensor([self.pos_x[1], self.pos_y[1], self.pos_z[1]])
        return torch.maximum(torch.minimum(pos, high), low)

    def clamp_rpy(self, rpy: torch.Tensor) -> torch.Tensor:
        low = rpy.new_tensor([self.roll[0], self.pitch[0], self.yaw[0]])
        high = rpy.new_tensor([self.roll[1], self.pitch[1], self.yaw[1]])
        return torch.maximum(torch.minimum(rpy, high), low)

    def clamp_base_vel(self, vel: torch.Tensor) -> torch.Tensor:
        low = vel.new_tensor([self.lin_vel_x[0], self.lin_vel_y[0], self.ang_vel_z[0]])
        high = vel.new_tensor([self.lin_vel_x[1], self.lin_vel_y[1], self.ang_vel_z[1]])
        return torch.maximum(torch.minimum(vel, high), low)


DEFAULT_WORKSPACE = ExcitationWorkspace()
