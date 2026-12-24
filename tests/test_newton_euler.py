"""Unit tests for the payload Newton-Euler layer."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load_pinn import load_pinn_package  # noqa: E402

load_pinn_package()

from LeggedManip_Lab.pinn.physics.newton_euler import payload_wrench  # noqa: E402


def test_static_payload_matches_gravity():
    mass = torch.tensor([[2.0]])
    com = torch.zeros(1, 3)
    inertia = torch.eye(3).unsqueeze(0) * 0.01
    zeros = torch.zeros(1, 3)
    gravity = torch.tensor([[0.0, 0.0, -9.81]])
    wrench = payload_wrench(mass, com, inertia, zeros, zeros, zeros, gravity)
    expected_force = torch.tensor([[0.0, 0.0, 19.62]])
    assert torch.allclose(wrench[:, :3], expected_force, atol=1.0e-5)
    assert torch.allclose(wrench[:, 3:], torch.zeros(1, 3), atol=1.0e-5)


def test_newton_euler_is_differentiable():
    mass = torch.tensor([[1.5]], requires_grad=True)
    com = torch.tensor([[0.02, -0.01, 0.03]], requires_grad=True)
    inertia = (torch.eye(3).unsqueeze(0) * 0.02).requires_grad_(True)
    linear_acc = torch.tensor([[0.3, -0.2, 9.7]])
    angular_vel = torch.tensor([[0.4, 0.1, -0.3]])
    angular_acc = torch.tensor([[1.0, -0.5, 0.2]])
    gravity = torch.tensor([[0.0, 0.0, -9.81]])
    wrench = payload_wrench(mass, com, inertia, linear_acc, angular_vel, angular_acc, gravity)
    wrench.sum().backward()
    assert mass.grad is not None and torch.isfinite(mass.grad).all()
    assert com.grad is not None and torch.isfinite(com.grad).all()
    assert inertia.grad is not None and torch.isfinite(inertia.grad).all()


if __name__ == "__main__":
    test_static_payload_matches_gravity()
    test_newton_euler_is_differentiable()
    print("test_newton_euler passed")
