"""Unit tests for payload excitation trajectories and information metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load_pinn import load_pinn_package  # noqa: E402

load_pinn_package()

from LeggedManip_Lab.pinn.excitation.factory import make_generator  # noqa: E402
from LeggedManip_Lab.pinn.excitation.information_matrix import information_metrics  # noqa: E402
from LeggedManip_Lab.pinn.excitation.kinematics import ee_motion_from_pose  # noqa: E402
from LeggedManip_Lab.pinn.excitation.payload_regressor import payload_regressor, wrench_from_regressor  # noqa: E402
from LeggedManip_Lab.pinn.excitation.trajectory_optimizer import FourierCemOptimizer  # noqa: E402
from LeggedManip_Lab.pinn.physics.inertia_constraints import inertia_to_pinocchio  # noqa: E402
from LeggedManip_Lab.pinn.physics.newton_euler import payload_wrench  # noqa: E402


def _rollout(name: str, duration: float = 6.0, dt: float = 0.02) -> torch.Tensor:
    generator = make_generator(name, 1, "cpu", dt=dt)
    steps = int(duration / dt)
    pos = []
    quat = []
    for step in range(steps):
        sample = generator.sample(torch.tensor([step * dt]))
        pos.append(sample.ee_pos[0])
        quat.append(sample.ee_quat[0])
    return ee_motion_from_pose(torch.stack(pos), torch.stack(quat), dt)


def test_regressor_matches_newton_euler():
    torch.manual_seed(0)
    mass = torch.tensor([[1.4]])
    com = torch.tensor([[0.03, -0.02, 0.04]])
    inertia = torch.diag(torch.tensor([0.012, 0.010, 0.008])).unsqueeze(0)
    params = inertia_to_pinocchio(mass, com, inertia)
    linear_acc = torch.tensor([[0.4, -0.3, 9.5]])
    angular_vel = torch.tensor([[0.5, -0.2, 0.3]])
    angular_acc = torch.tensor([[1.1, 0.4, -0.6]])
    gravity = torch.tensor([[0.2, -0.1, -9.80]])
    wrench = payload_wrench(mass, com, inertia, linear_acc, angular_vel, angular_acc, gravity)
    regressor = payload_regressor(linear_acc, angular_vel, angular_acc, gravity)
    reconstructed = wrench_from_regressor(regressor, params)
    assert torch.allclose(reconstructed, wrench, atol=1.0e-5)


def test_static_motion_does_not_excite_inertia():
    motion = torch.zeros(40, 12)
    motion[:, 11] = -9.81
    metrics = information_metrics(motion)
    assert metrics["rank"] < 10
    assert metrics["inertia_lambda_min"] < 1.0e-6
    assert metrics["mass_info"] > 1.0


def test_orientation_excitation_improves_inertia_information():
    translation = information_metrics(_rollout("lissajous"))
    rotation = information_metrics(_rollout("orientation"))
    assert rotation["inertia_lambda_min"] > translation["inertia_lambda_min"]
    assert rotation["rank"] >= translation["rank"]


def test_generators_stay_inside_workspace():
    for name in ("static_pose", "lissajous", "orientation", "fourier", "coupled_motion", "mixed"):
        generator = make_generator(name, 8, "cpu")
        sample = generator.sample(torch.linspace(0.0, 2.0, 8))
        assert torch.all(sample.ee_pos[:, 0] >= 0.50 - 1.0e-5)
        assert torch.all(sample.ee_pos[:, 0] <= 0.85 + 1.0e-5)
        assert torch.allclose(sample.ee_quat.norm(dim=-1), torch.ones(8), atol=1.0e-5)


def test_cem_optimizer_returns_finite_score():
    optimizer = FourierCemOptimizer(harmonics=2, population=6, iterations=2, elite_ratio=0.5)

    def score(sine: torch.Tensor, cosine: torch.Tensor) -> torch.Tensor:
        return sine.pow(2).mean(dim=(1, 2)) + cosine.pow(2).mean(dim=(1, 2))

    result = optimizer.optimize(score)
    assert torch.isfinite(torch.tensor(result["score"]))
    assert result["sine"].shape == (6, 2)


if __name__ == "__main__":
    test_regressor_matches_newton_euler()
    test_static_motion_does_not_excite_inertia()
    test_orientation_excitation_improves_inertia_information()
    test_generators_stay_inside_workspace()
    test_cem_optimizer_returns_finite_score()
    print("test_excitation passed")
