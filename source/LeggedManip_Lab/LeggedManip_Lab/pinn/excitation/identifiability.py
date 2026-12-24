"""Online identifiability monitor for realized payload motion."""

from __future__ import annotations

import torch

from .friction_regressor import arm_friction_regressor
from .information_matrix import (
    batched_information_metrics,
    dual_information_metrics,
    fisher_information_from_regressor,
    schur_payload_information,
)
from .whole_body_regressor import whole_body_payload_regressor


class IdentifiabilityMonitor:
    """Track sliding-window payload information from realized simulator motion."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        window_length: int = 20,
        long_horizon: int = 250,
        max_envs: int = 256,
        regularization: float = 1.0e-6,
    ) -> None:
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.window_length = window_length
        self.long_horizon = long_horizon
        self.max_envs = min(max_envs, num_envs)
        self.regularization = regularization
        self.env_ids = torch.arange(self.max_envs, device=self.device)
        self.motion = torch.zeros(self.max_envs, long_horizon, 12, device=self.device)
        self.jacobian = torch.zeros(self.max_envs, long_horizon, 6, 24, device=self.device)
        self.rotation = torch.zeros(self.max_envs, long_horizon, 3, 3, device=self.device)
        self.arm_vel = torch.zeros(self.max_envs, long_horizon, 6, device=self.device)
        self.counts = torch.zeros(self.max_envs, dtype=torch.long, device=self.device)
        self.dual_motion = None
        self.has_jacobian = False
        self.arm_column_ids = torch.arange(18, 24, device=self.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.motion.zero_()
            self.jacobian.zero_()
            self.rotation.zero_()
            self.arm_vel.zero_()
            self.counts.zero_()
            return
        local = env_ids[env_ids < self.max_envs]
        if local.numel() == 0:
            return
        self.motion[local] = 0.0
        self.jacobian[local] = 0.0
        self.rotation[local] = 0.0
        self.arm_vel[local] = 0.0
        self.counts[local] = 0

    def update(
        self,
        ee_motion: torch.Tensor,
        dones: torch.Tensor | None = None,
        jacobian: torch.Tensor | None = None,
        rotation: torch.Tensor | None = None,
        arm_vel: torch.Tensor | None = None,
        arm_column_ids: torch.Tensor | None = None,
        dual_motion: torch.Tensor | None = None,
    ) -> None:
        if dual_motion is not None:
            if self.dual_motion is None:
                self.dual_motion = dual_motion.new_zeros(self.max_envs, self.window_length, 72)
            self.dual_motion = self.dual_motion.roll(-1, 1)
            self.dual_motion[:, -1] = dual_motion[self.env_ids].detach()
        motion = ee_motion[self.env_ids].detach()
        self.motion = torch.roll(self.motion, shifts=-1, dims=1)
        self.motion[:, -1] = motion
        if jacobian is not None and rotation is not None and arm_vel is not None:
            self.has_jacobian = True
            jac = jacobian[self.env_ids].detach()
            if jac.shape[-1] != self.jacobian.shape[-1]:
                padded = jac.new_zeros(jac.shape[0], 6, 24)
                cols = min(24, jac.shape[-1])
                padded[..., :cols] = jac[..., :cols]
                jac = padded
            self.jacobian = torch.roll(self.jacobian, shifts=-1, dims=1)
            self.jacobian[:, -1] = jac
            self.rotation = torch.roll(self.rotation, shifts=-1, dims=1)
            self.rotation[:, -1] = rotation[self.env_ids].detach()
            self.arm_vel = torch.roll(self.arm_vel, shifts=-1, dims=1)
            self.arm_vel[:, -1] = arm_vel[self.env_ids].detach()
            if arm_column_ids is not None:
                self.arm_column_ids = arm_column_ids.to(device=self.device, dtype=torch.long)
        self.counts = torch.clamp(self.counts + 1, max=self.long_horizon)
        if dones is not None:
            done_ids = torch.nonzero(dones.reshape(-1) > 0, as_tuple=False).squeeze(-1)
            self.reset(done_ids)

    def metrics(self) -> dict[str, float]:
        ready = self.counts >= self.window_length
        if not bool(ready.any()):
            return {}
        window = self.motion[ready, -self.window_length :]
        metrics = _prefix(batched_information_metrics(window, regularization=self.regularization), "window")
        if self.dual_motion is not None:
            metrics.update(dual_information_metrics(self.dual_motion[ready], self.regularization))
        long_ready = self.counts >= self.long_horizon
        if bool(long_ready.any()):
            long_metrics = batched_information_metrics(
                self.motion[long_ready],
                regularization=self.regularization,
            )
            metrics.update(_prefix(long_metrics, "horizon"))
        if self.has_jacobian and bool(ready.any()):
            metrics.update(self._whole_body_metrics(ready))
        return metrics

    def _whole_body_metrics(self, ready: torch.Tensor) -> dict[str, float]:
        motion = self.motion[ready, -self.window_length :]
        jacobian = self.jacobian[ready, -self.window_length :]
        rotation = self.rotation[ready, -self.window_length :]
        arm_vel = self.arm_vel[ready, -self.window_length :]
        blocks = whole_body_payload_regressor(motion, jacobian, rotation, self.arm_column_ids)
        base_metrics = batched_information_metrics(
            regressor=blocks["base"],
            regularization=self.regularization,
            row_std=1.0,
        )
        arm_metrics = batched_information_metrics(
            regressor=blocks["arm"],
            regularization=self.regularization,
            row_std=0.10,
        )
        friction = arm_friction_regressor(arm_vel)
        payload_given_friction = schur_payload_information(
            blocks["arm"].double(),
            friction.double(),
            regularization=self.regularization,
        )
        eig_min = torch.linalg.eigvalsh(payload_given_friction).clamp_min(0.0)[..., 0]
        out = _prefix(base_metrics, "base")
        out.update(_prefix(arm_metrics, "arm"))
        out["friction_lambda_min"] = float(eig_min.mean().item())
        out["friction_logdet"] = float(torch.logdet(payload_given_friction).mean().item())
        return out


def _prefix(metrics: dict[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def fim_from_regressor_window(regressor: torch.Tensor, regularization: float = 1.0e-6) -> torch.Tensor:
    return fisher_information_from_regressor(regressor, regularization=regularization)
