"""PINN-only command terms that track designed excitation trajectories."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand

from LeggedManip_Lab.pinn.config.pinn_cfg import PINN_CFG
from LeggedManip_Lab.pinn.excitation.factory import make_generator

from .pose_command_b import UniformBodyPoseCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .cfg.command_cfg import UniformPoseCommandCfg, UniformVelocityCommandCfg


def _command_layer_cfg() -> dict:
    return PINN_CFG.get("excitation", {}).get("command_layer", {})


def _curriculum_cfg() -> dict:
    return PINN_CFG.get("curriculum", {})


def _episode_time(env: ManagerBasedEnv) -> torch.Tensor:
    step_dt = float(getattr(env, "step_dt", 0.02))
    return env.episode_length_buf.to(dtype=torch.float32) * step_dt


def _as_id_tensor(env_ids: Sequence[int], device: torch.device | str) -> torch.Tensor:
    return torch.as_tensor(env_ids, device=device, dtype=torch.long).reshape(-1)


class ExcitationBodyPoseCommand(UniformBodyPoseCommand):
    """Switch between random loco-manipulation poses and excitation trajectories."""

    cfg: UniformPoseCommandCfg

    def __init__(self, cfg: UniformPoseCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.layer_cfg = _command_layer_cfg()
        self.curriculum_enabled = bool(_curriculum_cfg().get("enabled", False))
        self.command_mode = "random"
        self.generator = None
        self.latest_base_vel = torch.zeros(self.num_envs, 3, device=self.device)
        if self.curriculum_enabled:
            self.set_mode("random", resample=False)
        elif self.layer_cfg.get("enabled", False):
            self.set_mode(str(self.layer_cfg.get("mode", "mixed")), resample=False)
        else:
            self.set_mode("random", resample=False)

    def set_mode(self, mode: str, resample: bool = True) -> None:
        mode = str(mode)
        self.command_mode = mode
        if mode == "random":
            self.generator = None
            self.cfg.resampling_time_range = (2.0, 4.0)
            self.latest_base_vel.zero_()
        else:
            self.generator = make_generator(
                mode,
                self.num_envs,
                self.device,
                cfg=self.layer_cfg,
                dt=float(getattr(self._env, "step_dt", 0.02)),
            )
            self.cfg.resampling_time_range = (1.0e6, 1.0e6)
            self.generator.reset(torch.arange(self.num_envs, device=self.device))
        if resample:
            self._resample(torch.arange(self.num_envs, device=self.device))

    def _resample_command(self, env_ids: Sequence[int]):
        if self.command_mode == "random" or self.generator is None:
            super()._resample_command(env_ids)
            ids = _as_id_tensor(env_ids, self.device)
            if ids.numel() > 0:
                self.latest_base_vel[ids] = 0.0
            return
        ids = _as_id_tensor(env_ids, self.device)
        self.generator.reset(ids)
        self._write_excitation()

    def _update_command(self):
        if self.command_mode == "random" or self.generator is None:
            return
        self._write_excitation()

    def _write_excitation(self) -> None:
        sample = self.generator.sample(_episode_time(self._env))
        self.pose_command_b[:, :3] = sample.ee_pos
        self.pose_command_b[:, 3:] = sample.ee_quat
        self.latest_base_vel[:] = sample.base_vel


class ExcitationVelocityCommand(UniformVelocityCommand):
    """Follow random locomotion commands or the excitation base velocity."""

    cfg: UniformVelocityCommandCfg

    def set_mode(self, mode: str, resample: bool = True) -> None:
        if str(mode) == "random":
            self.cfg.resampling_time_range = (10.0, 10.0)
        else:
            self.cfg.resampling_time_range = (1.0e6, 1.0e6)
        if resample:
            self._resample(torch.arange(self.num_envs, device=self.device))

    def _update_metrics(self):
        max_command_step = float(getattr(self._env, "max_episode_length", 1000))
        self.metrics["error_vel_xy"] += (
            torch.norm(self.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b[:, :2], dim=-1) / max_command_step
        )
        self.metrics["error_vel_yaw"] += (
            torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_ang_vel_b[:, 2]) / max_command_step
        )

    def _update_command(self):
        pose_term = self._env.command_manager.get_term("ee_pose")
        mode = getattr(pose_term, "command_mode", "mixed")
        if mode == "random":
            super()._update_command()
            return
        latest = getattr(pose_term, "latest_base_vel", None)
        if latest is None:
            super()._update_command()
            return
        self.vel_command_b[:] = latest
        self.is_standing_env[:] = torch.linalg.norm(latest, dim=-1) < 1.0e-4


def apply_command_mode(env, mode: str) -> None:
    """Switch EE pose and base-velocity commands for every environment."""
    unwrapped = getattr(env, "unwrapped", env)
    pose_term = unwrapped.command_manager.get_term("ee_pose")
    vel_term = unwrapped.command_manager.get_term("base_velocity")
    if hasattr(pose_term, "set_mode"):
        pose_term.set_mode(mode, resample=True)
    if hasattr(vel_term, "set_mode"):
        vel_term.set_mode(mode, resample=True)
