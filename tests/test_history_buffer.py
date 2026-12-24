"""Unit tests for the per-environment PINN history buffer."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load_pinn import load_pinn_package  # noqa: E402

load_pinn_package()

from LeggedManip_Lab.pinn.storage.history_buffer import HistoryBuffer  # noqa: E402


def test_history_resets_independently():
    buf = HistoryBuffer(num_envs=2, history_length=4, obs_dim=3, device="cpu")
    obs = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    buf.update(obs)
    for step in range(3):
        buf.update(obs + step + 1)
    assert torch.all(buf.valid_mask())
    dones = torch.tensor([1.0, 0.0])
    next_obs = torch.tensor([[9.0, 9.0, 9.0], [8.0, 8.0, 8.0]])
    buf.update(next_obs, dones)
    assert not bool(buf.valid_mask()[0])
    assert bool(buf.valid_mask()[1])
    assert torch.allclose(buf.get()[0, -1], next_obs[0])
    assert torch.allclose(buf.get()[0, :-1], torch.zeros(3, 3))


if __name__ == "__main__":
    test_history_resets_independently()
    print("test_history_buffer passed")
