"""Persistent arm excitation used only during PINN joint training."""

from __future__ import annotations

import torch


class ArmPersistentExcitation:
    """Add bounded multi-sine offsets to the six Z1 action channels."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        action_scale: float = 0.25,
        amplitude_range: tuple[float, float] = (0.10, 0.35),
        frequency_range: tuple[float, float] = (0.2, 1.0),
        harmonics: int = 3,
        arm_action_slice: slice = slice(12, 18),
    ) -> None:
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.action_scale = action_scale
        self.amplitude_range = amplitude_range
        self.frequency_range = frequency_range
        self.harmonics = harmonics
        self.arm_action_slice = arm_action_slice
        self.num_arm = 6
        self.amplitude = torch.zeros(num_envs, self.num_arm, harmonics, device=self.device)
        self.frequency = torch.zeros_like(self.amplitude)
        self.phase = torch.zeros_like(self.amplitude)
        self.reset(torch.arange(num_envs, device=self.device))

    def reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        count = env_ids.numel()
        amp_low, amp_high = self.amplitude_range
        freq_low, freq_high = self.frequency_range
        self.amplitude[env_ids] = amp_low + (amp_high - amp_low) * torch.rand(
            count, self.num_arm, self.harmonics, device=self.device
        )
        self.frequency[env_ids] = freq_low + (freq_high - freq_low) * torch.rand(
            count, self.num_arm, self.harmonics, device=self.device
        )
        self.phase[env_ids] = 2.0 * torch.pi * torch.rand(
            count, self.num_arm, self.harmonics, device=self.device
        )

    def action_offset(self, time_s: torch.Tensor) -> torch.Tensor:
        time_s = time_s.reshape(-1, 1, 1).to(device=self.device, dtype=self.amplitude.dtype)
        wave = torch.sin(2.0 * torch.pi * self.frequency * time_s + self.phase)
        delta_q = (self.amplitude * wave).sum(dim=-1)
        return delta_q / max(self.action_scale, 1.0e-6)

    def apply(self, actions: torch.Tensor, time_s: torch.Tensor, clip: float | None = 10.0) -> torch.Tensor:
        excited = actions.clone()
        excited[:, self.arm_action_slice] = excited[:, self.arm_action_slice] + self.action_offset(time_s)
        if clip is not None:
            excited = excited.clamp(-clip, clip)
        return excited
