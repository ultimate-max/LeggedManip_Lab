"""Finite Fourier excitation in task space and joint space."""

from __future__ import annotations

import torch

from .rotations import quat_from_euler_xyz
from .trajectory_generator import TrajectoryGenerator, TrajectorySample
from .workspace import ExcitationWorkspace


def fourier_series(
    time_s: torch.Tensor,
    offset: torch.Tensor,
    sine_coeff: torch.Tensor,
    cosine_coeff: torch.Tensor,
    fundamental_hz: float,
) -> torch.Tensor:
    """Evaluate ``q0 + sum_k [a_k sin(k w t) + b_k cos(k w t)]``."""
    harmonics = sine_coeff.shape[-1]
    time_s = time_s.reshape(-1, 1, 1)
    k = torch.arange(1, harmonics + 1, device=sine_coeff.device, dtype=sine_coeff.dtype)
    omega = 2.0 * torch.pi * fundamental_hz * k
    phase = omega * time_s
    wave = sine_coeff * torch.sin(phase) + cosine_coeff * torch.cos(phase)
    return offset + wave.sum(dim=-1)


def enforce_fourier_boundary(
    sine_coeff: torch.Tensor,
    cosine_coeff: torch.Tensor,
    fundamental_hz: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project Fourier coefficients so velocity and acceleration vanish at the period boundary.

    For ``q = q0 + sum [a_k sin(k w t) + b_k cos(k w t)]`` the conditions
    ``qd(0)=0`` and ``qdd(0)=0`` are equivalent to ``sum k a_k = 0`` and
    ``sum k^2 b_k = 0``. The returned offset correction keeps the home pose.
    """
    harmonics = sine_coeff.shape[-1]
    k = torch.arange(1, harmonics + 1, device=sine_coeff.device, dtype=sine_coeff.dtype)
    sine = sine_coeff.clone()
    cosine = cosine_coeff.clone()
    if harmonics >= 2:
        sine[..., -1] = -(sine[..., :-1] * k[:-1]).sum(dim=-1) / k[-1]
        cosine[..., -1] = -(cosine[..., :-1] * k[:-1].square()).sum(dim=-1) / k[-1].square()
    else:
        sine.zero_()
        cosine.zero_()
    offset_shift = cosine.sum(dim=-1)
    _ = fundamental_hz
    return sine, cosine, offset_shift


class FourierPoseGenerator(TrajectoryGenerator):
    """Finite Fourier EE pose trajectory that keeps the original pose command interface."""

    mode_name = "fourier"

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        harmonics: int = 4,
        fundamental_frequency: float = 0.15,
        pos_amplitude: tuple[float, float, float] = (0.06, 0.08, 0.05),
        rpy_amplitude: tuple[float, float, float] = (0.25, 0.22, 0.25),
        workspace: ExcitationWorkspace | None = None,
        dt: float = 0.02,
        enforce_boundary: bool = True,
    ) -> None:
        super().__init__(num_envs, device, workspace=workspace, dt=dt)
        self.harmonics = harmonics
        self.fundamental_frequency = fundamental_frequency
        self.pos_amplitude = torch.tensor(pos_amplitude, device=self.device)
        self.rpy_amplitude = torch.tensor(rpy_amplitude, device=self.device)
        self.center_pos = torch.tensor(self.workspace.center_pos, device=self.device)
        self.enforce_boundary = enforce_boundary
        self.sine = torch.zeros(num_envs, 6, harmonics, device=self.device)
        self.cosine = torch.zeros_like(self.sine)
        self.offset_shift = torch.zeros(num_envs, 6, device=self.device)
        self.reset(torch.arange(num_envs, device=self.device))

    def reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        count = env_ids.numel()
        scale = torch.cat([self.pos_amplitude, self.rpy_amplitude]).view(1, 6, 1)
        decay = torch.arange(1, self.harmonics + 1, device=self.device, dtype=torch.float32).reciprocal()
        noise_s = 2.0 * torch.rand(count, 6, self.harmonics, device=self.device) - 1.0
        noise_c = 2.0 * torch.rand(count, 6, self.harmonics, device=self.device) - 1.0
        sine = noise_s * scale * decay
        cosine = noise_c * scale * decay
        if self.enforce_boundary:
            sine, cosine, shift = enforce_fourier_boundary(sine, cosine, self.fundamental_frequency)
            self.offset_shift[env_ids] = shift
        else:
            self.offset_shift[env_ids] = 0.0
        self.sine[env_ids] = sine
        self.cosine[env_ids] = cosine

    def set_coefficients(self, sine: torch.Tensor, cosine: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        if self.enforce_boundary:
            sine, cosine, shift = enforce_fourier_boundary(sine, cosine, self.fundamental_frequency)
        else:
            shift = torch.zeros(sine.shape[0], 6, device=sine.device, dtype=sine.dtype)
        if env_ids is None:
            self.sine[:] = sine
            self.cosine[:] = cosine
            self.offset_shift[:] = shift
            return
        self.sine[env_ids] = sine
        self.cosine[env_ids] = cosine
        self.offset_shift[env_ids] = shift

    def sample(self, time_s: torch.Tensor) -> TrajectorySample:
        time_s = time_s.to(device=self.device).reshape(-1)
        offset = torch.zeros(self.num_envs, 6, device=self.device)
        offset[:, :3] = self.center_pos
        offset = offset - self.offset_shift
        pose = fourier_series(time_s, offset, self.sine, self.cosine, self.fundamental_frequency)
        pos = self.workspace.clamp_position(pose[:, :3])
        rpy = self.workspace.clamp_rpy(pose[:, 3:])
        quat = quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])
        return TrajectorySample(
            ee_pos=pos,
            ee_quat=quat,
            base_vel=self._zeros_base_vel(),
            mode=self._mode_ids(3),
        )


class JointFourierGenerator:
    """Swevers-style finite Fourier series on the six Z1 joints."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        harmonics: int = 4,
        fundamental_frequency: float = 0.15,
        amplitude: float = 0.18,
        q0: tuple[float, ...] = (0.0, 0.6, -1.0, 0.0, 0.4, 0.0),
        enforce_boundary: bool = True,
    ) -> None:
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.harmonics = harmonics
        self.fundamental_frequency = fundamental_frequency
        self.amplitude = amplitude
        self.q0 = torch.tensor(q0, device=self.device)
        self.enforce_boundary = enforce_boundary
        self.sine = torch.zeros(num_envs, 6, harmonics, device=self.device)
        self.cosine = torch.zeros_like(self.sine)
        self.offset_shift = torch.zeros(num_envs, 6, device=self.device)
        self.reset(torch.arange(num_envs, device=self.device))

    def reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        count = env_ids.numel()
        decay = torch.arange(1, self.harmonics + 1, device=self.device, dtype=torch.float32).reciprocal()
        sine = (2.0 * torch.rand(count, 6, self.harmonics, device=self.device) - 1.0) * self.amplitude * decay
        cosine = (2.0 * torch.rand(count, 6, self.harmonics, device=self.device) - 1.0) * self.amplitude * decay
        if self.enforce_boundary:
            sine, cosine, shift = enforce_fourier_boundary(sine, cosine, self.fundamental_frequency)
            self.offset_shift[env_ids] = shift
        else:
            self.offset_shift[env_ids] = 0.0
        self.sine[env_ids] = sine
        self.cosine[env_ids] = cosine

    def sample(self, time_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        time_s = time_s.to(device=self.device).reshape(-1)
        offset = self.q0.expand(self.num_envs, 6) - self.offset_shift
        q = fourier_series(time_s, offset, self.sine, self.cosine, self.fundamental_frequency)
        harmonics = self.harmonics
        t = time_s.reshape(-1, 1, 1)
        k = torch.arange(1, harmonics + 1, device=self.device, dtype=self.sine.dtype)
        omega = 2.0 * torch.pi * self.fundamental_frequency * k
        phase = omega * t
        qd = (omega * (self.sine * torch.cos(phase) - self.cosine * torch.sin(phase))).sum(dim=-1)
        qdd = (-(omega * omega) * (self.sine * torch.sin(phase) + self.cosine * torch.cos(phase))).sum(dim=-1)
        return q, qd, qdd
