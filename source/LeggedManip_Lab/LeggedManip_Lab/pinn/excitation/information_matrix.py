"""Fisher information metrics for payload excitation trajectories."""

from __future__ import annotations

import torch

from .payload_regressor import payload_regressor

DEFAULT_PARAM_SCALE = (1.0, 0.10, 0.10, 0.10, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01)


def _as_scale(scale: torch.Tensor | tuple[float, ...] | None, like: torch.Tensor) -> torch.Tensor:
    param_dim = like.shape[-1]
    if scale is None:
        if param_dim == len(DEFAULT_PARAM_SCALE):
            scale = DEFAULT_PARAM_SCALE
        else:
            return like.new_ones(param_dim)
    if not torch.is_tensor(scale):
        scale = like.new_tensor(scale)
    return scale.to(device=like.device, dtype=like.dtype)


def stacked_regressor(ee_motion: torch.Tensor) -> torch.Tensor:
    """Build ``Y`` from EE motion ``[a_O, omega, alpha, gravity]``.

    Args:
        ee_motion: Shape ``[..., 12]`` or ``[T, 12]``.
    """
    linear_acc = ee_motion[..., 0:3]
    angular_vel = ee_motion[..., 3:6]
    angular_acc = ee_motion[..., 6:9]
    gravity = ee_motion[..., 9:12]
    return payload_regressor(linear_acc, angular_vel, angular_acc, gravity)


def _whiten_regressor(
    regressor: torch.Tensor,
    param_scale: torch.Tensor | tuple[float, ...] | None,
    row_std: float | torch.Tensor,
) -> torch.Tensor:
    scale = _as_scale(param_scale, regressor)
    weighted = regressor * scale.reshape((1,) * (regressor.ndim - 2) + (1, regressor.shape[-1]))
    if torch.is_tensor(row_std):
        noise = row_std.to(device=regressor.device, dtype=regressor.dtype)
        return weighted / noise.reshape((1,) * (regressor.ndim - 2) + (noise.numel(), 1))
    return weighted / float(row_std)


def fisher_information_from_regressor(
    regressor: torch.Tensor,
    param_scale: torch.Tensor | tuple[float, ...] | None = None,
    row_std: float | torch.Tensor = 1.0,
    regularization: float = 1.0e-6,
    param_dim: int | None = None,
    reduce: str = "all",
) -> torch.Tensor:
    """Compute a FIM from a regressor ``[..., rows, params]``.

    ``reduce='all'`` sums every sample into one matrix. ``reduce='batch'`` keeps
    the leading batch dimension and sums the remaining sample axes.
    """
    weighted = _whiten_regressor(regressor, param_scale, row_std)
    param_dim = weighted.shape[-1] if param_dim is None else param_dim
    if reduce == "batch":
        flat = weighted.reshape(weighted.shape[0], -1, param_dim)
    else:
        flat = weighted.reshape(-1, param_dim)
    fim = torch.matmul(flat.transpose(-1, -2), flat)
    eye = torch.eye(param_dim, device=fim.device, dtype=fim.dtype)
    return fim + regularization * eye


def fisher_information(
    ee_motion: torch.Tensor,
    param_scale: torch.Tensor | tuple[float, ...] | None = None,
    force_std: float = 1.0,
    torque_std: float = 0.10,
    regularization: float = 1.0e-6,
) -> torch.Tensor:
    """Compute the scaled payload FIM from realized or commanded EE motion."""
    regressor = stacked_regressor(ee_motion)
    noise = regressor.new_tensor([force_std] * 3 + [torque_std] * 3)
    return fisher_information_from_regressor(
        regressor,
        param_scale=param_scale,
        row_std=noise,
        regularization=regularization,
        param_dim=10,
        reduce="all",
    )


def _metrics_from_regressor(
    regressor: torch.Tensor,
    fim: torch.Tensor,
    regularization: float,
    rank_tol: float,
) -> dict[str, float]:
    flat = regressor.reshape(-1, regressor.shape[-1])
    singular = torch.linalg.svdvals(flat)
    rank = int((singular > rank_tol * singular.max().clamp_min(1.0e-12)).sum().item())
    eigvals = torch.linalg.eigvalsh(fim).clamp_min(regularization)
    inv = torch.linalg.inv(fim)
    metrics = {
        "rank": float(rank),
        "logdet": float(torch.logdet(fim).item()),
        "lambda_min": float(eigvals[0].item()),
        "lambda_max": float(eigvals[-1].item()),
        "a_optimality": float(torch.trace(inv).item()),
        "condition_number": float((eigvals[-1] / eigvals[0]).item()),
        "sigma_min": float(singular[-1].item()),
        "sigma_max": float(singular[0].item()),
    }
    if fim.shape[-1] >= 10:
        metrics["mass_info"] = float(fim[0, 0].item())
        metrics["com_lambda_min"] = float(torch.linalg.eigvalsh(fim[1:4, 1:4]).clamp_min(0.0).min().item())
        metrics["inertia_lambda_min"] = float(torch.linalg.eigvalsh(fim[4:10, 4:10]).clamp_min(0.0).min().item())
    return metrics


def information_metrics(
    ee_motion: torch.Tensor,
    param_scale: torch.Tensor | tuple[float, ...] | None = None,
    force_std: float = 1.0,
    torque_std: float = 0.10,
    regularization: float = 1.0e-6,
    rank_tol: float = 1.0e-4,
) -> dict[str, float]:
    """Return rank, D/E/A-optimality and condition number of the payload FIM."""
    regressor = stacked_regressor(ee_motion)
    fim = fisher_information(
        ee_motion,
        param_scale=param_scale,
        force_std=force_std,
        torque_std=torque_std,
        regularization=regularization,
    )
    return _metrics_from_regressor(regressor, fim, regularization, rank_tol)


def batched_information_metrics(
    ee_motion: torch.Tensor | None = None,
    regressor: torch.Tensor | None = None,
    param_scale: torch.Tensor | tuple[float, ...] | None = None,
    force_std: float = 1.0,
    torque_std: float = 0.10,
    row_std: float | torch.Tensor | None = None,
    regularization: float = 1.0e-6,
    rank_tol: float = 1.0e-4,
) -> dict[str, float]:
    """Average identifiability metrics over a batch of trajectories ``[N, T, ...]``."""
    if regressor is None:
        if ee_motion is None:
            raise ValueError("Either ee_motion or regressor must be provided.")
        regressor = stacked_regressor(ee_motion)
        row_std = regressor.new_tensor([force_std] * 3 + [torque_std] * 3)
        param_dim = 10
    else:
        param_dim = regressor.shape[-1]
        if row_std is None:
            row_std = 1.0
    batched = (ee_motion is not None and ee_motion.ndim >= 3) or regressor.ndim >= 4
    fim = fisher_information_from_regressor(
        regressor,
        param_scale=param_scale if param_dim == 10 else None,
        row_std=row_std,
        regularization=regularization,
        param_dim=param_dim,
        reduce="batch" if batched else "all",
    )
    if fim.ndim == 2:
        return _metrics_from_regressor(regressor, fim, regularization, rank_tol)
    eigvals = torch.linalg.eigvalsh(fim).clamp_min(regularization)
    metrics = {
        "rank": float(_batched_rank(regressor, rank_tol).mean().item()),
        "logdet": float(torch.logdet(fim).mean().item()),
        "lambda_min": float(eigvals[..., 0].mean().item()),
        "lambda_max": float(eigvals[..., -1].mean().item()),
        "condition_number": float((eigvals[..., -1] / eigvals[..., 0]).mean().item()),
        "worst_lambda_min": float(eigvals[..., 0].min().item()),
    }
    if param_dim >= 10:
        metrics["mass_info"] = float(fim[..., 0, 0].mean().item())
        metrics["com_lambda_min"] = float(
            torch.linalg.eigvalsh(fim[..., 1:4, 1:4]).clamp_min(0.0)[..., 0].mean().item()
        )
        metrics["inertia_lambda_min"] = float(
            torch.linalg.eigvalsh(fim[..., 4:10, 4:10]).clamp_min(0.0)[..., 0].mean().item()
        )
    return metrics


def _batched_rank(regressor: torch.Tensor, rank_tol: float) -> torch.Tensor:
    flat = regressor.reshape(regressor.shape[0], -1, regressor.shape[-1])
    singular = torch.linalg.svdvals(flat)
    thresh = rank_tol * singular[..., :1].clamp_min(1.0e-12)
    return (singular > thresh).sum(dim=-1).to(dtype=regressor.dtype)


def schur_payload_information(
    payload_regressor: torch.Tensor,
    nuisance_regressor: torch.Tensor,
    regularization: float = 1.0e-6,
) -> torch.Tensor:
    """Return payload FIM after eliminating nuisance parameters by Schur complement."""
    # All three blocks must use exactly the same scaled design matrices.
    def flatten(y):
        weighted = _whiten_regressor(y, None, 1.0).double()
        return weighted.flatten(1, -2) if y.ndim >= 4 else weighted.reshape(-1, y.shape[-1])

    x, z = flatten(payload_regressor), flatten(nuisance_regressor)
    return conditional_information(x, z, regularization).to(payload_regressor.dtype)


def conditional_information(x, z, regularization=1e-6):
    """Regularized Schur complement in residual form to avoid cancellation."""
    eye_z = torch.eye(z.shape[-1], device=z.device, dtype=z.dtype)
    eye_x = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
    coeff = torch.linalg.solve(z.mT @ z + regularization * eye_z, z.mT @ x)
    residual = x - z @ coeff
    return residual.mT @ residual + regularization * (eye_x + coeff.mT @ coeff)


def windowed_lambda_min(
    ee_motion: torch.Tensor,
    window_length: int,
    param_scale: torch.Tensor | tuple[float, ...] | None = None,
    regularization: float = 1.0e-6,
) -> torch.Tensor:
    """Minimum FIM eigenvalue over overlapping sliding windows of realized motion."""
    if ee_motion.shape[0] < window_length:
        return fisher_information(ee_motion, param_scale=param_scale, regularization=regularization).new_zeros(1)
    values = []
    for start in range(0, ee_motion.shape[0] - window_length + 1):
        fim = fisher_information(
            ee_motion[start : start + window_length],
            param_scale=param_scale,
            regularization=regularization,
        )
        values.append(torch.linalg.eigvalsh(fim).clamp_min(0.0)[0])
    return torch.stack(values)


def sliding_window_metrics(
    ee_motion: torch.Tensor,
    window_length: int,
    regularization: float = 1.0e-6,
) -> dict[str, float]:
    """Mean and worst-window identifiability over overlapping history windows."""
    if ee_motion.shape[0] < window_length:
        metrics = information_metrics(ee_motion, regularization=regularization)
        return {
            "window_logdet": metrics["logdet"],
            "window_lambda_min": metrics["lambda_min"],
            "worst_lambda_min": metrics["lambda_min"],
            "window_rank": metrics["rank"],
        }
    logdets = []
    lambda_mins = []
    ranks = []
    for start in range(0, ee_motion.shape[0] - window_length + 1):
        metrics = information_metrics(ee_motion[start : start + window_length], regularization=regularization)
        logdets.append(metrics["logdet"])
        lambda_mins.append(metrics["lambda_min"])
        ranks.append(metrics["rank"])
    lambda_tensor = ee_motion.new_tensor(lambda_mins)
    return {
        "window_logdet": float(sum(logdets) / len(logdets)),
        "window_lambda_min": float(lambda_tensor.mean().item()),
        "worst_lambda_min": float(lambda_tensor.min().item()),
        "window_rank": float(sum(ranks) / len(ranks)),
    }


def dual_information_metrics(motion, regularization=1e-6):
    """Conditional information given the other load, evaluated over a real time window."""
    from .whole_body_regressor import dual_regressor

    y = dual_regressor(motion).double()
    scale = y.new_tensor([10.] + [2.]*3 + [0.2]*6 + list(DEFAULT_PARAM_SCALE))
    noise = y.new_tensor([1.]*3 + [0.1]*9)
    x = ((y * scale) / noise[:, None]).flatten(1, 2)
    gram = x.mT @ x
    eig = torch.linalg.eigvalsh(gram)
    out = {
        "combined_rank": (eig > eig[:, -1:] * 1e-12).sum(-1).double().mean().item(),
        "combined_logdet": (eig.clamp_min(0) + regularization).log().sum(-1).mean().item(),
        "combined_lambda_min": eig[:, 0].clamp_min(0).mean().item(),
    }
    base, ee = x.split(10, -1)
    for name, target, nuisance in (("base_given_ee", base, ee), ("ee_given_base", ee, base)):
        fim = conditional_information(target, nuisance, regularization)
        out[name + "_lambda_min"] = torch.linalg.eigvalsh(fim)[:, 0].mean().item()
    return out
