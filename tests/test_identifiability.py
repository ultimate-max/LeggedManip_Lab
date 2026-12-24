"""Unit tests for whole-body regressors, sliding-window FIM and Fourier boundaries."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load_pinn import load_pinn_package  # noqa: E402

load_pinn_package()

from LeggedManip_Lab.pinn.excitation.fourier_generator import (  # noqa: E402
    JointFourierGenerator,
    enforce_fourier_boundary,
)
from LeggedManip_Lab.pinn.excitation.friction_regressor import arm_friction_regressor  # noqa: E402
from LeggedManip_Lab.pinn.excitation.identifiability import IdentifiabilityMonitor  # noqa: E402
from LeggedManip_Lab.pinn.excitation.information_matrix import (  # noqa: E402
    information_metrics,
    schur_payload_information,
    sliding_window_metrics,
)
from LeggedManip_Lab.pinn.excitation.kinematics import ee_motion_from_pose  # noqa: E402
from LeggedManip_Lab.pinn.excitation.factory import make_generator  # noqa: E402
from LeggedManip_Lab.pinn.excitation.payload_regressor import payload_regressor  # noqa: E402
from LeggedManip_Lab.pinn.excitation.whole_body_regressor import (  # noqa: E402
    project_payload_regressor,
    rotate_wrench_regressor,
    whole_body_payload_regressor,
)
from LeggedManip_Lab.pinn.physics.inertia_constraints import inertia_to_pinocchio  # noqa: E402
from LeggedManip_Lab.pinn.physics.newton_euler import payload_wrench  # noqa: E402


def _rollout(name: str, duration: float = 4.0, dt: float = 0.02) -> torch.Tensor:
    generator = make_generator(name, 1, "cpu", dt=dt)
    steps = int(duration / dt)
    pos = []
    quat = []
    for step in range(steps):
        sample = generator.sample(torch.tensor([step * dt]))
        pos.append(sample.ee_pos[0])
        quat.append(sample.ee_quat[0])
    return ee_motion_from_pose(torch.stack(pos), torch.stack(quat), dt)


def test_identity_projection_recovers_wrench_regressor():
    torch.manual_seed(0)
    motion = torch.randn(5, 12)
    motion[:, 9:12] = torch.tensor([0.0, 0.0, -9.81])
    regressor = payload_regressor(motion[:, 0:3], motion[:, 3:6], motion[:, 6:9], motion[:, 9:12])
    rotation = torch.eye(3).expand(5, 3, 3)
    jacobian = torch.eye(6).unsqueeze(0).expand(5, 6, 6)
    projected = project_payload_regressor(jacobian, rotate_wrench_regressor(regressor, rotation))
    assert torch.allclose(projected, regressor, atol=1.0e-5)


def test_whole_body_regressor_shapes():
    motion = torch.zeros(3, 4, 12)
    motion[..., 11] = -9.81
    jacobian = torch.zeros(3, 4, 6, 24)
    jacobian[..., :, 6:] = 0.1
    rotation = torch.eye(3).expand(3, 4, 3, 3)
    blocks = whole_body_payload_regressor(motion, jacobian, rotation, list(range(18, 24)))
    assert blocks["base"].shape == (3, 4, 6, 10)
    assert blocks["arm"].shape == (3, 4, 6, 10)


def test_sliding_window_detects_short_history_gap():
    translation = sliding_window_metrics(_rollout("lissajous"), window_length=20)
    rotation = sliding_window_metrics(_rollout("orientation"), window_length=20)
    full = information_metrics(_rollout("orientation", duration=6.0))
    assert rotation["window_lambda_min"] > translation["window_lambda_min"]
    assert full["lambda_min"] > rotation["window_lambda_min"]


def test_friction_schur_does_not_increase_payload_information():
    payload = torch.randn(30, 6, 10)
    friction = arm_friction_regressor(torch.randn(30, 6))
    payload_fim = torch.matmul(
        payload.reshape(-1, 10).transpose(0, 1),
        payload.reshape(-1, 10),
    ) + 1.0e-6 * torch.eye(10)
    reduced = schur_payload_information(payload, friction)
    assert torch.linalg.eigvalsh(reduced)[0] <= torch.linalg.eigvalsh(payload_fim)[0] + 1.0e-4


def test_fourier_boundary_zeros_start_velocity_and_acceleration():
    generator = JointFourierGenerator(4, "cpu", harmonics=5, enforce_boundary=True)
    q0, qd0, qdd0 = generator.sample(torch.zeros(4))
    period = 1.0 / generator.fundamental_frequency
    qT, qdT, qddT = generator.sample(torch.full((4,), period))
    assert torch.allclose(qd0, torch.zeros_like(qd0), atol=1.0e-5)
    assert torch.allclose(qdd0, torch.zeros_like(qdd0), atol=1.0e-4)
    assert torch.allclose(q0, qT, atol=1.0e-5)
    assert torch.allclose(qd0, qdT, atol=1.0e-5)


def test_monitor_reports_window_metrics():
    monitor = IdentifiabilityMonitor(num_envs=2, device="cpu", window_length=5, long_horizon=8, max_envs=2)
    motion = torch.zeros(2, 12)
    motion[:, 11] = -9.81
    jacobian = torch.eye(6).unsqueeze(0).repeat(2, 1, 1)
    jacobian = torch.nn.functional.pad(jacobian, (0, 18))
    rotation = torch.eye(3).unsqueeze(0).repeat(2, 1, 1)
    arm_vel = torch.zeros(2, 6)
    for _ in range(8):
        monitor.update(motion, jacobian=jacobian, rotation=rotation, arm_vel=arm_vel)
    metrics = monitor.metrics()
    assert "window_rank" in metrics
    assert metrics["window_inertia_lambda_min"] < 1.0e-4
    sine = torch.randn(2, 6, 3)
    cosine = torch.randn(2, 6, 3)
    sine_b, cosine_b, _ = enforce_fourier_boundary(sine, cosine, 0.15)
    k = torch.arange(1, 4, dtype=sine.dtype)
    assert torch.allclose((sine_b * k).sum(-1), torch.zeros(2, 6), atol=1.0e-5)
    mass = torch.tensor([[1.2]])
    com = torch.zeros(1, 3)
    inertia = torch.eye(3).unsqueeze(0) * 0.01
    params = inertia_to_pinocchio(mass, com, inertia)
    wrench = payload_wrench(
        mass,
        com,
        inertia,
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.tensor([[0.0, 0.0, -9.81]]),
    )
    assert wrench.shape[-1] == 6
    assert params.shape[-1] == 10


if __name__ == "__main__":
    test_identity_projection_recovers_wrench_regressor()
    test_whole_body_regressor_shapes()
    test_sliding_window_detects_short_history_gap()
    test_friction_schur_does_not_increase_payload_information()
    test_fourier_boundary_zeros_start_velocity_and_acceleration()
    test_monitor_reports_window_metrics()
    print("test_identifiability passed")
