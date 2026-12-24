"""Multi-pose static excitation for mass and COM identification."""

from __future__ import annotations

import torch

from .rotations import quat_from_euler_xyz, quintic_blend, slerp
from .trajectory_generator import TrajectoryGenerator, TrajectorySample
from .workspace import ExcitationWorkspace

# Workspace-feasible poses. P5 x is shifted from 0.45 to 0.50 to stay inside B2-Z1 limits.
DEFAULT_STATIC_POSES = (
    (0.50, 0.00, 0.20, 0.00, 0.00, 0.00),
    (0.55, 0.20, 0.15, 0.52, 0.00, 0.00),
    (0.55, -0.20, 0.15, -0.52, 0.00, 0.00),
    (0.60, 0.00, 0.25, 0.00, 0.50, 0.00),
    (0.50, 0.00, 0.30, 0.00, -0.50, 0.00),
    (0.50, 0.15, 0.10, 0.52, 0.44, 0.30),
)


class StaticPoseGenerator(TrajectoryGenerator):
    """Hold several EE poses and blend between them with a quintic polynomial."""

    mode_name = "static_pose"

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        poses: tuple[tuple[float, ...], ...] = DEFAULT_STATIC_POSES,
        hold_time: float = 1.0,
        transition_time: float = 1.0,
        workspace: ExcitationWorkspace | None = None,
        dt: float = 0.02,
    ) -> None:
        super().__init__(num_envs, device, workspace=workspace, dt=dt)
        pose_tensor = torch.tensor(poses, device=self.device, dtype=torch.float32)
        pose_tensor[:, :3] = self.workspace.clamp_position(pose_tensor[:, :3])
        pose_tensor[:, 3:] = self.workspace.clamp_rpy(pose_tensor[:, 3:])
        self.poses = pose_tensor
        self.hold_time = hold_time
        self.transition_time = max(transition_time, dt)
        self.segment_time = self.hold_time + self.transition_time
        self.order = torch.arange(self.poses.shape[0], device=self.device).repeat(num_envs, 1)
        self.reset(torch.arange(num_envs, device=self.device))

    def reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        count = env_ids.numel()
        noise = torch.rand(count, self.poses.shape[0], device=self.device)
        self.order[env_ids] = torch.argsort(noise, dim=-1)

    def sample(self, time_s: torch.Tensor) -> TrajectorySample:
        time_s = time_s.to(device=self.device).reshape(-1)
        num_poses = self.poses.shape[0]
        cycle = num_poses * self.segment_time
        phase = torch.remainder(time_s, cycle)
        index = torch.clamp((phase / self.segment_time).long(), max=num_poses - 1)
        local = phase - index.float() * self.segment_time
        next_index = torch.remainder(index + 1, num_poses)
        gather = self.order.gather(1, index.unsqueeze(-1)).squeeze(-1)
        gather_next = self.order.gather(1, next_index.unsqueeze(-1)).squeeze(-1)
        pose = self.poses[gather]
        pose_next = self.poses[gather_next]
        tau = ((local - self.hold_time) / self.transition_time).clamp(0.0, 1.0)
        blend = quintic_blend(tau).unsqueeze(-1)
        pos = (1.0 - blend) * pose[:, :3] + blend * pose_next[:, :3]
        quat = quat_from_euler_xyz(pose[:, 3], pose[:, 4], pose[:, 5])
        quat_next = quat_from_euler_xyz(pose_next[:, 3], pose_next[:, 4], pose_next[:, 5])
        ee_quat = slerp(quat, quat_next, quintic_blend(tau))
        return TrajectorySample(
            ee_pos=self.workspace.clamp_position(pos),
            ee_quat=ee_quat,
            base_vel=self._zeros_base_vel(),
            mode=self._mode_ids(0),
        )
