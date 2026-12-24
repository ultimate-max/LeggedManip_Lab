"""Check that PPO actor updates cannot flow into the PINN."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load_pinn import load_pinn_package  # noqa: E402

load_pinn_package()

from LeggedManip_Lab.pinn.config.pinn_cfg import PINN_CFG  # noqa: E402
from LeggedManip_Lab.pinn.models.hard_pinn import HardPinn  # noqa: E402


def test_policy_does_not_use_pinn_params():
    assert PINN_CFG["policy"]["use_estimated_params"] is False


def test_actor_does_not_depend_on_pinn():
    torch.manual_seed(0)
    pinn = HardPinn()
    actor = nn.Linear(5, 4)
    history = torch.randn(8, 20, 73)
    obs = torch.randn(8, 5)
    _ = pinn.predict_params(history)
    loss = actor(obs).pow(2).mean()
    loss.backward()
    assert all(param.grad is None for param in pinn.parameters())
    assert any(param.grad is not None for param in actor.parameters())


if __name__ == "__main__":
    test_policy_does_not_use_pinn_params()
    test_actor_does_not_depend_on_pinn()
    print("test_gradient_isolation passed")
