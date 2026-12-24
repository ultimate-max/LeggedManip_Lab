"""Cross-entropy search over finite Fourier excitation coefficients."""

from __future__ import annotations

from collections.abc import Callable

import torch

from .fourier_generator import FourierPoseGenerator
from .information_matrix import information_metrics
from .kinematics import ee_motion_from_pose


ScoreFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class FourierCemOptimizer:
    """GPU-friendly CEM over task-space Fourier coefficients."""

    def __init__(
        self,
        harmonics: int = 4,
        elite_ratio: float = 0.10,
        population: int = 64,
        iterations: int = 8,
        init_std: float = 0.04,
        device: torch.device | str = "cpu",
    ) -> None:
        self.harmonics = harmonics
        self.elite_ratio = elite_ratio
        self.population = population
        self.iterations = iterations
        self.init_std = init_std
        self.device = torch.device(device)
        self.dim = 2 * 6 * harmonics

    def _unpack(self, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        half = 6 * self.harmonics
        sine = theta[:, :half].reshape(-1, 6, self.harmonics)
        cosine = theta[:, half:].reshape(-1, 6, self.harmonics)
        return sine, cosine

    def default_score(self, duration: float = 8.0, dt: float = 0.02) -> ScoreFn:
        def score(sine: torch.Tensor, cosine: torch.Tensor) -> torch.Tensor:
            values = []
            steps = max(2, int(duration / dt))
            time = torch.arange(steps, device=sine.device, dtype=sine.dtype) * dt
            for index in range(sine.shape[0]):
                generator = FourierPoseGenerator(1, sine.device, harmonics=self.harmonics)
                generator.set_coefficients(sine[index : index + 1], cosine[index : index + 1])
                pos = []
                quat = []
                for t in time:
                    sample = generator.sample(t.expand(1))
                    pos.append(sample.ee_pos[0])
                    quat.append(sample.ee_quat[0])
                motion = ee_motion_from_pose(torch.stack(pos), torch.stack(quat), dt)
                values.append(motion.new_tensor(information_metrics(motion)["logdet"]))
            return torch.stack(values)

        return score

    def optimize(self, score_fn: ScoreFn | None = None) -> dict[str, torch.Tensor | float]:
        score_fn = score_fn or self.default_score()
        mean = torch.zeros(self.dim, device=self.device)
        std = torch.full((self.dim,), self.init_std, device=self.device)
        elite_count = max(1, int(self.population * self.elite_ratio))
        best_theta = mean.clone()
        best_score = float("-inf")
        for _ in range(self.iterations):
            noise = torch.randn(self.population, self.dim, device=self.device)
            theta = mean + std * noise
            sine, cosine = self._unpack(theta)
            scores = score_fn(sine, cosine)
            elite_idx = torch.topk(scores, elite_count).indices
            elite = theta[elite_idx]
            mean = elite.mean(dim=0)
            std = elite.std(dim=0, unbiased=False).clamp_min(1.0e-3)
            top = int(torch.argmax(scores).item())
            if float(scores[top]) > best_score:
                best_score = float(scores[top])
                best_theta = theta[top].clone()
        sine, cosine = self._unpack(best_theta.unsqueeze(0))
        return {
            "sine": sine[0],
            "cosine": cosine[0],
            "score": best_score,
            "mean": mean,
            "std": std,
        }
