"""Multi-axis orientation excitation for payload COM and inertia."""

from __future__ import annotations

import math

import torch

from .rotations import quat_from_euler_xyz, quat_from_rotvec, quat_mul
from .trajectory_generator import TrajectoryGenerator, TrajectorySample
from .workspace import ExcitationWorkspace


class Se3Generator(TrajectoryGenerator):
    """Hold a reachable position and excite EE orientation on SO(3)."""

    mode_name = "orientation"

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        amplitude_deg: tuple[float, float, float] = (20.0, 25.0, 20.0),
        frequency: tuple[float, float, float] = (0.35, 0.45, 0.55),
        workspace: ExcitationWorkspace | None = None,
        dt: float = 0.02,
    ) -> None:
        super().__init__(num_envs, device, workspace=workspace, dt=dt)
        amp = torch.tensor(amplitude_deg, device=self.device) * math.pi / 180.0
        limits = torch.tensor(
            [
                min(abs(self.workspace.roll[0]), abs(self.workspace.roll[1])),
                min(abs(self.workspace.pitch[0]), abs(self.workspace.pitch[1])),
                min(abs(self.workspace.yaw[0]), abs(self.workspace.yaw[1])),
            ],
            device=self.device,
        )
        self.amplitude = torch.minimum(amp, 0.90 * limits)
        self.frequency = torch.tensor(frequency, device=self.device)
        self.center = torch.tensor(self.workspace.center_pos, device=self.device)
        self.phase = torch.zeros(num_envs, 3, device=self.device)
        self.base_rpy = torch.zeros(num_envs, 3, device=self.device)
        self.reset(torch.arange(num_envs, device=self.device))

    def reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        count = env_ids.numel()
        self.phase[env_ids] = 2.0 * torch.pi * torch.rand(count, 3, device=self.device)
        self.base_rpy[env_ids] = 0.0

    def sample(self, time_s: torch.Tensor) -> TrajectorySample:
        time_s = time_s.to(device=self.device).reshape(-1, 1)
        rotvec = self.amplitude * torch.sin(2.0 * torch.pi * self.frequency * time_s + self.phase)
        base_quat = quat_from_euler_xyz(self.base_rpy[:, 0], self.base_rpy[:, 1], self.base_rpy[:, 2])
        ee_quat = quat_mul(base_quat, quat_from_rotvec(rotvec))
        pos = self.center.expand(self.num_envs, 3)
        return TrajectorySample(
            ee_pos=self.workspace.clamp_position(pos),
            ee_quat=ee_quat,
            base_vel=self._zeros_base_vel(),
            mode=self._mode_ids(2),
        )
