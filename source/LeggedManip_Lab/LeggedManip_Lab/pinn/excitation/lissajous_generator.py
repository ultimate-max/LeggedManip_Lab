"""Three-dimensional Lissajous excitation for translational payload dynamics."""

from __future__ import annotations

import torch

from .rotations import quat_from_euler_xyz
from .trajectory_generator import TrajectoryGenerator, TrajectorySample
from .workspace import ExcitationWorkspace


class LissajousGenerator(TrajectoryGenerator):
    """Track a bounded 3-D Lissajous EE position trajectory."""

    mode_name = "lissajous"

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        amplitude: tuple[float, float, float] = (0.08, 0.12, 0.06),
        frequency: tuple[float, float, float] = (0.20, 0.30, 0.40),
        workspace: ExcitationWorkspace | None = None,
        dt: float = 0.02,
    ) -> None:
        super().__init__(num_envs, device, workspace=workspace, dt=dt)
        self.amplitude = torch.tensor(amplitude, device=self.device)
        self.frequency = torch.tensor(frequency, device=self.device)
        self.center = torch.tensor(self.workspace.center_pos, device=self.device)
        self.phase = torch.zeros(num_envs, 3, device=self.device)
        self.rpy = torch.zeros(num_envs, 3, device=self.device)
        self.reset(torch.arange(num_envs, device=self.device))

    def reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        count = env_ids.numel()
        self.phase[env_ids] = 2.0 * torch.pi * torch.rand(count, 3, device=self.device)
        self.rpy[env_ids] = 0.0
        self.rpy[env_ids, 0] = 0.20 * (2.0 * torch.rand(count, device=self.device) - 1.0)
        self.rpy[env_ids, 1] = 0.15 * (2.0 * torch.rand(count, device=self.device) - 1.0)

    def sample(self, time_s: torch.Tensor) -> TrajectorySample:
        time_s = time_s.to(device=self.device).reshape(-1, 1)
        wave = torch.sin(2.0 * torch.pi * self.frequency * time_s + self.phase)
        pos = self.workspace.clamp_position(self.center + self.amplitude * wave)
        quat = quat_from_euler_xyz(self.rpy[:, 0], self.rpy[:, 1], self.rpy[:, 2])
        return TrajectorySample(
            ee_pos=pos,
            ee_quat=quat,
            base_vel=self._zeros_base_vel(),
            mode=self._mode_ids(1),
        )
