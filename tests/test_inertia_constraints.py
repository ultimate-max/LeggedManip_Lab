"""Unit tests for hard inertial-parameter constraints."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load_pinn import load_pinn_package  # noqa: E402

load_pinn_package()

from LeggedManip_Lab.pinn.physics.inertia_constraints import (  # noqa: E402
    hard_constrain_payload_params,
    pinocchio_to_inertia,
    pseudo_inertia_matrix,
    triangle_inequality_violation,
)


def test_hard_constraints_are_physically_consistent():
    torch.manual_seed(0)
    raw = torch.randn(256, 10)
    out = hard_constrain_payload_params(raw, mass_max=3.0, com_max=(0.1, 0.1, 0.1))
    mass = out["mass"]
    com = out["com"]
    inertia = out["inertia_com"]
    assert torch.all(mass > 0.0) and torch.all(mass < 3.0)
    assert torch.all(com.abs() <= 0.1 + 1.0e-6)
    eig_inertia = torch.linalg.eigvalsh(inertia)
    assert torch.all(eig_inertia > 0.0)
    assert torch.all(triangle_inequality_violation(inertia) < 1.0e-5)
    pseudo = pseudo_inertia_matrix(mass, com, out["inertia_origin"])
    assert torch.all(torch.linalg.eigvalsh(pseudo) > 0.0)
    recovered_mass, recovered_com, recovered_inertia = pinocchio_to_inertia(out["params"])
    assert torch.allclose(recovered_mass, mass, atol=1.0e-5)
    assert torch.allclose(recovered_com, com, atol=1.0e-5)
    assert torch.allclose(recovered_inertia, inertia, atol=1.0e-4)


if __name__ == "__main__":
    test_hard_constraints_are_physically_consistent()
    print("test_inertia_constraints passed")
