"""Per-environment observation history for the PINN encoder."""

from __future__ import annotations

import torch


class HistoryBuffer:
    """Maintain a fixed-length history window independently for every environment."""

    def __init__(self, num_envs: int, history_length: int, obs_dim: int, device: torch.device | str) -> None:
        self.num_envs = num_envs
        self.history_length = history_length
        self.obs_dim = obs_dim
        self.device = torch.device(device)
        self.buffer = torch.zeros(num_envs, history_length, obs_dim, device=self.device)
        self.counts = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self._initialized = False

    def reset(self, env_ids: torch.Tensor | None = None, obs: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.buffer.zero_()
            self.counts.zero_()
            if obs is not None:
                self.buffer[:, -1] = obs
                self.counts.fill_(1)
            return
        if env_ids.numel() == 0:
            return
        self.buffer[env_ids] = 0.0
        self.counts[env_ids] = 0
        if obs is not None:
            self.buffer[env_ids, -1] = obs[env_ids]
            self.counts[env_ids] = 1

    def update(self, obs: torch.Tensor, dones: torch.Tensor | None = None) -> None:
        if not self._initialized:
            self.reset(obs=obs)
            self._initialized = True
            return
        if dones is not None:
            done_ids = torch.nonzero(dones.reshape(-1) > 0, as_tuple=False).squeeze(-1)
            self.reset(done_ids, obs=obs)
            alive = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            if done_ids.numel() > 0:
                alive[done_ids] = False
            if alive.any():
                self._append(obs, alive)
            return
        self._append(obs)

    def _append(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        if mask is None:
            self.buffer = torch.roll(self.buffer, shifts=-1, dims=1)
            self.buffer[:, -1] = obs
            self.counts = torch.clamp(self.counts + 1, max=self.history_length)
            return
        rolled = torch.roll(self.buffer, shifts=-1, dims=1)
        rolled[:, -1] = obs
        self.buffer[mask] = rolled[mask]
        self.counts[mask] = torch.clamp(self.counts[mask] + 1, max=self.history_length)

    def get(self) -> torch.Tensor:
        return self.buffer

    def valid_mask(self) -> torch.Tensor:
        return self.counts >= self.history_length
