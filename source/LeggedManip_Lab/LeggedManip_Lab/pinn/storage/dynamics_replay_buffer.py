"""Replay buffer for PINN identification samples."""

from __future__ import annotations

import torch


class DynamicsReplayBuffer:
    """Store synchronized history, labels and end-effector motion."""

    def __init__(
        self,
        capacity: int,
        history_length: int,
        obs_dim: int,
        param_dim: int = 10,
        motion_dim: int = 12,
        device: torch.device | str = "cpu",
    ) -> None:
        self.capacity = capacity
        self.device = torch.device(device)
        self.history = torch.zeros(capacity, history_length, obs_dim, device=self.device)
        self.true_params = torch.zeros(capacity, param_dim, device=self.device)
        self.ee_motion = torch.zeros(capacity, motion_dim, device=self.device)
        self.prev_params = torch.zeros(capacity, param_dim, device=self.device)
        self.valid = torch.zeros(capacity, dtype=torch.bool, device=self.device)
        self.smooth_valid = torch.zeros(capacity, dtype=torch.bool, device=self.device)
        self.size = 0
        self.ptr = 0

    def add(
        self,
        history: torch.Tensor,
        true_params: torch.Tensor,
        ee_motion: torch.Tensor,
        valid_mask: torch.Tensor,
        prev_params: torch.Tensor | None = None,
        smooth_valid: torch.Tensor | None = None,
    ) -> None:
        history = history.detach()
        true_params = true_params.detach()
        ee_motion = ee_motion.detach()
        valid_mask = valid_mask.detach().bool()
        if prev_params is None:
            prev_params = torch.zeros_like(true_params)
        if smooth_valid is None:
            smooth_valid = torch.zeros_like(valid_mask)
        prev_params = prev_params.detach()
        smooth_valid = smooth_valid.detach().bool()

        selected = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        if selected.numel() == 0:
            return
        count = selected.numel()
        if count >= self.capacity:
            selected = selected[-self.capacity :]
            count = selected.numel()

        end = self.ptr + count
        if end <= self.capacity:
            self._write(slice(self.ptr, end), selected, history, true_params, ee_motion, prev_params, smooth_valid)
        else:
            first = self.capacity - self.ptr
            self._write(
                slice(self.ptr, self.capacity),
                selected[:first],
                history,
                true_params,
                ee_motion,
                prev_params,
                smooth_valid,
            )
            remain = count - first
            self._write(
                slice(0, remain),
                selected[first:],
                history,
                true_params,
                ee_motion,
                prev_params,
                smooth_valid,
            )
        self.ptr = (self.ptr + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def _write(self, dest, selected, history, true_params, ee_motion, prev_params, smooth_valid) -> None:
        self.history[dest].copy_(history[selected])
        self.true_params[dest].copy_(true_params[selected])
        self.ee_motion[dest].copy_(ee_motion[selected])
        self.prev_params[dest].copy_(prev_params[selected])
        self.valid[dest] = True
        self.smooth_valid[dest].copy_(smooth_valid[selected])

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty dynamics replay buffer.")
        indices = torch.randint(0, self.size, (batch_size,), device=self.device)
        return {
            "history": self.history[indices],
            "true_params": self.true_params[indices],
            "ee_motion": self.ee_motion[indices],
            "prev_params": self.prev_params[indices],
            "smooth_valid": self.smooth_valid[indices],
        }

    def __len__(self) -> int:
        return self.size
