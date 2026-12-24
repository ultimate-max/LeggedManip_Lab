"""Factory for the mixed excitation command generator."""

from __future__ import annotations

import torch

from .coupled_motion_generator import CoupledMotionGenerator
from .fourier_generator import FourierPoseGenerator
from .lissajous_generator import LissajousGenerator
from .se3_generator import Se3Generator
from .static_pose_generator import StaticPoseGenerator
from .trajectory_generator import MixedTrajectoryGenerator, TrajectoryGenerator
from .workspace import DEFAULT_WORKSPACE, ExcitationWorkspace


def make_generator(
    name: str,
    num_envs: int,
    device: torch.device | str,
    cfg: dict | None = None,
    workspace: ExcitationWorkspace | None = None,
    dt: float = 0.02,
) -> TrajectoryGenerator:
    cfg = cfg or {}
    workspace = workspace or DEFAULT_WORKSPACE
    if name == "static_pose":
        static_cfg = cfg.get("static_pose", {})
        return StaticPoseGenerator(
            num_envs,
            device,
            hold_time=float(static_cfg.get("hold_time", 1.0)),
            transition_time=float(cfg.get("trajectory", {}).get("transition_time", 1.0)),
            workspace=workspace,
            dt=dt,
        )
    if name == "lissajous":
        lis_cfg = cfg.get("lissajous", {})
        return LissajousGenerator(
            num_envs,
            device,
            amplitude=tuple(lis_cfg.get("amplitude", (0.08, 0.12, 0.06))),
            frequency=tuple(lis_cfg.get("frequency", (0.20, 0.30, 0.40))),
            workspace=workspace,
            dt=dt,
        )
    if name == "orientation":
        ori_cfg = cfg.get("orientation", {})
        return Se3Generator(
            num_envs,
            device,
            amplitude_deg=tuple(ori_cfg.get("amplitude_deg", (20.0, 25.0, 20.0))),
            frequency=tuple(ori_cfg.get("frequency", (0.35, 0.45, 0.55))),
            workspace=workspace,
            dt=dt,
        )
    if name == "fourier":
        fou_cfg = cfg.get("fourier", {})
        return FourierPoseGenerator(
            num_envs,
            device,
            harmonics=int(fou_cfg.get("harmonics", 4)),
            fundamental_frequency=float(fou_cfg.get("fundamental_frequency", 0.15)),
            workspace=workspace,
            dt=dt,
            enforce_boundary=bool(fou_cfg.get("enforce_boundary", True)),
        )
    if name == "coupled_motion":
        return CoupledMotionGenerator(num_envs, device, workspace=workspace, dt=dt)
    if name == "mixed":
        return make_mixed_generator(num_envs, device, cfg=cfg, workspace=workspace, dt=dt)
    raise ValueError(f"Unknown excitation generator: {name}")


def make_mixed_generator(
    num_envs: int,
    device: torch.device | str,
    cfg: dict | None = None,
    workspace: ExcitationWorkspace | None = None,
    dt: float = 0.02,
) -> MixedTrajectoryGenerator:
    cfg = cfg or {}
    names = ("static_pose", "lissajous", "orientation", "fourier", "coupled_motion")
    generators = {name: make_generator(name, num_envs, device, cfg=cfg, workspace=workspace, dt=dt) for name in names}
    probabilities = {name: float(cfg.get(name, {}).get("probability", 0.20)) for name in names}
    return MixedTrajectoryGenerator(
        num_envs,
        device,
        generators=generators,
        probabilities=probabilities,
        workspace=workspace,
        dt=dt,
    )
