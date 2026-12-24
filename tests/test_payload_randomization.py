"""Unit tests for geometry-consistent payload sampling and merge."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load_pinn import load_pinn_package  # noqa: E402

load_pinn_package()

from LeggedManip_Lab.pinn.physics.inertia_constraints import triangle_inequality_violation  # noqa: E402
from LeggedManip_Lab.pinn.physics.payload_dynamics import (  # noqa: E402
    merge_inertial_parameters,
    sample_payload_inertial_parameters,
)


def test_sampled_payloads_are_physical():
    sample = sample_payload_inertial_parameters(128, device="cpu")
    loaded = ~sample["empty"]
    assert torch.all(sample["mass"] >= 0.0) and torch.all(sample["mass"] <= 2.0)
    if loaded.any():
        inertia = sample["inertia_com"][loaded]
        assert torch.all(torch.linalg.eigvalsh(inertia) > 0.0)
        assert torch.all(triangle_inequality_violation(inertia) < 1.0e-5)
        assert torch.all(sample["com"][loaded].abs() <= 0.1 + 1.0e-6)


def test_empty_payload_keeps_body_parameters():
    mass_body = torch.tensor([0.4, 0.4])
    com_body = torch.tensor([[0.01, 0.0, 0.02], [0.01, 0.0, 0.02]])
    inertia_body = torch.eye(3).unsqueeze(0).repeat(2, 1, 1) * 0.001
    mass_payload = torch.tensor([0.0, 1.0])
    com_payload = torch.tensor([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]])
    inertia_payload = torch.zeros(2, 3, 3)
    inertia_payload[1] = torch.eye(3) * 0.002
    merged_mass, merged_com, merged_inertia = merge_inertial_parameters(
        mass_body, com_body, inertia_body, mass_payload, com_payload, inertia_payload
    )
    assert torch.allclose(merged_mass[0], mass_body[0])
    assert torch.allclose(merged_com[0], com_body[0])
    assert torch.allclose(merged_inertia[0], inertia_body[0])
    assert merged_mass[1] > mass_body[1]
    assert torch.all(torch.linalg.eigvalsh(merged_inertia[1]) > 0.0)


if __name__ == "__main__":
    test_sampled_payloads_are_physical()
    test_empty_payload_keeps_body_parameters()
    print("test_payload_randomization passed")
