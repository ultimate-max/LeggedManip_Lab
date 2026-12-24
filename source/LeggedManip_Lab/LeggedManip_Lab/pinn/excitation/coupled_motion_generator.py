"""Base and arm coupled excitation for floating-base loco-manipulation."""

from __future__ import annotations

import torch

from .lissajous_generator import LissajousGenerator
from .se3_generator import Se3Generator
from .trajectory_generator import TrajectoryGenerator, TrajectorySample
from .workspace import ExcitationWorkspace

COUPLED_MODES = ("E1", "E2", "E3", "E4", "E5")


class CoupledMotionGenerator(TrajectoryGenerator):
    """Combine base velocity excitation with EE translation and rotation."""

    mode_name = "coupled_motion"

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        workspace: ExcitationWorkspace | None = None,
        dt: float = 0.02,
    ) -> None:
        super().__init__(num_envs, device, workspace=workspace, dt=dt)
        self.lissajous = LissajousGenerator(num_envs, device, workspace=self.workspace, dt=dt)
        self.orientation = Se3Generator(num_envs, device, workspace=self.workspace, dt=dt)
        self.mode = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.phase = torch.zeros(num_envs, 3, device=self.device)
        self.reset(torch.arange(num_envs, device=self.device))

    def reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        count = env_ids.numel()
        self.mode[env_ids] = torch.randint(0, len(COUPLED_MODES), (count,), device=self.device)
        self.phase[env_ids] = 2.0 * torch.pi * torch.rand(count, 3, device=self.device)
        self.lissajous.reset(env_ids)
        self.orientation.reset(env_ids)

    def sample(self, time_s: torch.Tensor) -> TrajectorySample:
        time_s = time_s.to(device=self.device).reshape(-1)
        trans = self.lissajous.sample(time_s)
        rot = self.orientation.sample(time_s)
        pos = trans.ee_pos.clone()
        quat = rot.ee_quat.clone()
        t = time_s.unsqueeze(-1)
        wave = torch.sin(2.0 * torch.pi * torch.tensor([0.20, 0.25, 0.18], device=self.device) * t + self.phase)
        base_vel = torch.zeros(self.num_envs, 3, device=self.device)
        e1 = self.mode == 0
        e2 = self.mode == 1
        e3 = self.mode == 2
        e4 = self.mode == 3
        e5 = self.mode == 4
        pos = pos.clone()
        if bool(e1.any()):
            pos[e1, 1] = trans.ee_pos[e1, 1]
            quat[e1] = trans.ee_quat[e1]
        if bool(e2.any()):
            base_vel[e2, 0] = 0.25 * wave[e2, 0]
            pos[e2, 0] = trans.ee_pos[e2, 0]
        if bool(e3.any()):
            base_vel[e3, 1] = 0.18 * wave[e3, 1]
            pos[e3, 1] = self.workspace.center_pos[1] - 0.10 * wave[e3, 1]
        if bool(e4.any()):
            base_vel[e4, 2] = 0.25 * wave[e4, 2]
            quat[e4] = rot.ee_quat[e4]
        if bool(e5.any()):
            base_vel[e5, 0] = 0.30
            base_vel[e5, 1] = 0.10 * wave[e5, 1]
            pos[e5] = trans.ee_pos[e5]
            quat[e5] = rot.ee_quat[e5]
        return TrajectorySample(
            ee_pos=self.workspace.clamp_position(pos),
            ee_quat=quat,
            base_vel=self.workspace.clamp_base_vel(base_vel),
            mode=self.mode + 10,
        )
