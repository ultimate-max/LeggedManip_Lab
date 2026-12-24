"""Unit tests for identification baselines and excitation offsets."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load_pinn import load_pinn_package  # noqa: E402

load_pinn_package()

from LeggedManip_Lab.pinn.physics.inertia_constraints import inertia_to_pinocchio  # noqa: E402
from LeggedManip_Lab.pinn.utils.excitation import ArmPersistentExcitation  # noqa: E402
from LeggedManip_Lab.pinn.utils.metrics import identification_metrics  # noqa: E402


def test_zero_com_baseline_matches_uniform_range():
    torch.manual_seed(0)
    mass = torch.full((4096, 1), 1.0)
    com = (torch.rand(4096, 3) * 0.2) - 0.1
    inertia = torch.eye(3).unsqueeze(0).repeat(4096, 1, 1) * 0.002
    params = inertia_to_pinocchio(mass, com, inertia)
    zero_pred = inertia_to_pinocchio(mass, torch.zeros_like(com), inertia)
    metrics = identification_metrics(zero_pred, params)
    assert 90.0 < metrics["com_zero_baseline_mm"] < 102.0
    assert abs(metrics["com_error_mm"] - metrics["com_zero_baseline_mm"]) < 1.0e-4
    assert metrics["com_x_mae_mm"] > 40.0


def test_arm_excitation_only_changes_arm_actions():
    torch.manual_seed(1)
    pe = ArmPersistentExcitation(num_envs=8, device="cpu")
    actions = torch.zeros(8, 18)
    excited = pe.apply(actions, torch.linspace(0.0, 1.0, 8))
    assert torch.allclose(excited[:, :12], actions[:, :12])
    assert not torch.allclose(excited[:, 12:], actions[:, 12:])


if __name__ == "__main__":
    test_zero_com_baseline_matches_uniform_range()
    test_arm_excitation_only_changes_arm_actions()
    print("test_identification_metrics passed")
