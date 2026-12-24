"""Base types and mixed sampler for payload excitation trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .workspace import DEFAULT_WORKSPACE, ExcitationWorkspace


@dataclass
class TrajectorySample:
    """Command sample in the arm mounting frame."""

    ee_pos: torch.Tensor
    ee_quat: torch.Tensor
    base_vel: torch.Tensor
    mode: torch.Tensor


class TrajectoryGenerator:
    """Batched excitation trajectory generator."""

    mode_name = "base"

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        workspace: ExcitationWorkspace | None = None,
        dt: float = 0.02,
    ) -> None:
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.workspace = workspace or DEFAULT_WORKSPACE
        self.dt = dt

    def reset(self, env_ids: torch.Tensor) -> None:
        raise NotImplementedError

    def sample(self, time_s: torch.Tensor) -> TrajectorySample:
        raise NotImplementedError

    def _zeros_base_vel(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, 3, device=self.device)

    def _mode_ids(self, mode: int) -> torch.Tensor:
        return torch.full((self.num_envs,), mode, device=self.device, dtype=torch.long)


class MixedTrajectoryGenerator(TrajectoryGenerator):
    """Sample one excitation family independently for every environment."""

    mode_name = "mixed"

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        generators: dict[str, TrajectoryGenerator],
        probabilities: dict[str, float] | None = None,
        workspace: ExcitationWorkspace | None = None,
        dt: float = 0.02,
    ) -> None:
        super().__init__(num_envs, device, workspace=workspace, dt=dt)
        if not generators:
            raise ValueError("MixedTrajectoryGenerator requires at least one generator.")
        self.generators = generators
        self.mode_names = list(generators.keys())
        probs = []
        for name in self.mode_names:
            probs.append(1.0 if probabilities is None else float(probabilities.get(name, 0.0)))
        prob_tensor = torch.tensor(probs, device=self.device, dtype=torch.float32).clamp_min(0.0)
        if float(prob_tensor.sum()) <= 0.0:
            prob_tensor = torch.ones_like(prob_tensor)
        self.probabilities = prob_tensor / prob_tensor.sum()
        self.mode_index = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.reset(torch.arange(num_envs, device=self.device))

    def reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        sampled = torch.multinomial(self.probabilities, env_ids.numel(), replacement=True)
        self.mode_index[env_ids] = sampled
        for generator in self.generators.values():
            generator.reset(env_ids)

    def sample(self, time_s: torch.Tensor) -> TrajectorySample:
        time_s = time_s.to(device=self.device).reshape(-1)
        ee_pos = torch.zeros(self.num_envs, 3, device=self.device)
        ee_quat = torch.zeros(self.num_envs, 4, device=self.device)
        ee_quat[:, 0] = 1.0
        base_vel = torch.zeros(self.num_envs, 3, device=self.device)
        mode = self.mode_index.clone()
        for index, name in enumerate(self.mode_names):
            mask = self.mode_index == index
            if not bool(mask.any()):
                continue
            sample = self.generators[name].sample(time_s)
            ee_pos[mask] = sample.ee_pos[mask]
            ee_quat[mask] = sample.ee_quat[mask]
            base_vel[mask] = sample.base_vel[mask]
        return TrajectorySample(ee_pos=ee_pos, ee_quat=ee_quat, base_vel=base_vel, mode=mode)
