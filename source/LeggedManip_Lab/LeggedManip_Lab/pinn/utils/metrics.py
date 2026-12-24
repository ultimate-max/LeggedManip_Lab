"""Identification and physics-consistency metrics."""

from __future__ import annotations

import torch

from LeggedManip_Lab.pinn.physics.inertia_constraints import (
    pinocchio_to_inertia,
    pseudo_inertia_matrix,
    triangle_inequality_violation,
)


def identification_metrics(
    pred_params: torch.Tensor,
    true_params: torch.Tensor,
    empty_mass_threshold: float = 0.05,
    min_inertia_norm: float = 1.0e-4,
) -> dict[str, float]:
    pred_mass, pred_com, pred_inertia = pinocchio_to_inertia(pred_params)
    true_mass, true_com, true_inertia = pinocchio_to_inertia(true_params)
    loaded = true_mass.squeeze(-1) >= empty_mass_threshold
    mass_err = (pred_mass - true_mass).abs()
    metrics = {
        "mass_mae_kg": mass_err.mean().item(),
        "mass_rmse_kg": torch.sqrt(((pred_mass - true_mass) ** 2).mean()).item(),
        "predicted_mass_mean": pred_mass.mean().item(),
        "predicted_mass_std": pred_mass.std(unbiased=False).item(),
        "true_mass_mean": true_mass.mean().item(),
        "true_mass_std": true_mass.std(unbiased=False).item(),
        "mass_mean_baseline_kg": (true_mass - true_mass.mean()).abs().mean().item(),
        "mass_zero_baseline_kg": true_mass.abs().mean().item(),
    }
    if loaded.any():
        com_delta = pred_com[loaded] - true_com[loaded]
        com_err = torch.linalg.norm(com_delta, dim=-1)
        zero_com_err = torch.linalg.norm(true_com[loaded], dim=-1)
        inertia_ref = torch.linalg.norm(true_inertia[loaded], dim=(-2, -1))
        inertia_valid = inertia_ref >= min_inertia_norm
        metrics["com_error_mm"] = (com_err.mean() * 1000.0).item()
        metrics["com_norm_error_mm"] = metrics["com_error_mm"]
        metrics["com_x_mae_mm"] = (com_delta[:, 0].abs().mean() * 1000.0).item()
        metrics["com_y_mae_mm"] = (com_delta[:, 1].abs().mean() * 1000.0).item()
        metrics["com_z_mae_mm"] = (com_delta[:, 2].abs().mean() * 1000.0).item()
        metrics["com_zero_baseline_mm"] = (zero_com_err.mean() * 1000.0).item()
        metrics["predicted_com_std_mm"] = (pred_com[loaded].std(unbiased=False).mean() * 1000.0).item()
        if inertia_valid.any():
            inertia_err = torch.linalg.norm(
                pred_inertia[loaded][inertia_valid] - true_inertia[loaded][inertia_valid],
                dim=(-2, -1),
            )
            metrics["inertia_relative_error"] = (inertia_err / inertia_ref[inertia_valid]).mean().item()
        else:
            metrics["inertia_relative_error"] = 0.0
    else:
        metrics["com_error_mm"] = 0.0
        metrics["com_norm_error_mm"] = 0.0
        metrics["com_x_mae_mm"] = 0.0
        metrics["com_y_mae_mm"] = 0.0
        metrics["com_z_mae_mm"] = 0.0
        metrics["com_zero_baseline_mm"] = 0.0
        metrics["predicted_com_std_mm"] = 0.0
        metrics["inertia_relative_error"] = 0.0
    return metrics


def physics_metrics(pred_params: torch.Tensor) -> dict[str, float]:
    mass, com, inertia_com = pinocchio_to_inertia(pred_params)
    inertia_origin = inertia_com + _parallel(mass.squeeze(-1), com)
    pseudo = pseudo_inertia_matrix(mass, com, inertia_origin)
    min_inertia = torch.linalg.eigvalsh(inertia_com)[..., 0]
    min_pseudo = torch.linalg.eigvalsh(pseudo)[..., 0]
    triangle = triangle_inequality_violation(inertia_com)
    invalid = (min_inertia < -1.0e-6) | (min_pseudo < -1.0e-6) | (triangle > 1.0e-5)
    return {
        "min_inertia_eigenvalue": min_inertia.min().item(),
        "min_pseudo_inertia_eigenvalue": min_pseudo.min().item(),
        "triangle_inequality_violation": triangle.mean().item(),
        "invalid_parameter_ratio": invalid.float().mean().item(),
    }


def wrench_metrics(pred_wrench: torch.Tensor, true_wrench: torch.Tensor) -> dict[str, float]:
    force_rmse = torch.sqrt(((pred_wrench[..., 0:3] - true_wrench[..., 0:3]) ** 2).mean())
    torque_rmse = torch.sqrt(((pred_wrench[..., 3:6] - true_wrench[..., 3:6]) ** 2).mean())
    return {
        "force_rmse_N": float(force_rmse),
        "torque_rmse_Nm": float(torque_rmse),
    }


def _parallel(mass: torch.Tensor, com: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(3, device=com.device, dtype=com.dtype).expand(com.shape[:-1] + (3, 3))
    com_sq = (com * com).sum(dim=-1, keepdim=True).unsqueeze(-1)
    outer = com.unsqueeze(-1) * com.unsqueeze(-2)
    return mass.reshape(mass.shape + (1, 1)) * (com_sq * eye - outer)


def inertia_metrics(pred, target, unit_prior, threshold=0.05):
    """Compare geometry against a fixed isotropic mass-only prior on the same samples."""
    pm, _, pi = pinocchio_to_inertia(pred)
    tm, _, ti = pinocchio_to_inertia(target)
    keep = (tm[:, 0] >= threshold) & (torch.linalg.matrix_norm(ti) >= 1e-4)
    out = {"inertia_valid_count": int(keep.sum())}
    if not keep.any():
        return out
    pi, ti, pm, tm = pi[keep], ti[keep], pm[keep], tm[keep]
    error = torch.linalg.matrix_norm(pi - ti)
    ref = torch.linalg.matrix_norm(ti)
    rel = error / ref
    prior = torch.eye(3, device=ti.device, dtype=ti.dtype) * unit_prior
    baseline = torch.linalg.matrix_norm(tm[..., None] * prior - ti)
    estimated = torch.linalg.matrix_norm(pm[..., None] * prior - ti)
    out.update({
        "inertia_abs_rmse": error.square().mean().sqrt().item(),
        "inertia_relative_median": rel.median().item(),
        "inertia_relative_p90": torch.quantile(rel, 0.9).item(),
        "inertia_global_nrmse": (error.norm() / ref.norm()).item(),
        "inertia_mass_only_baseline": (baseline / ref).mean().item(),
        "inertia_est_mass_baseline": (estimated / ref).mean().item(),
        "unit_inertia_error": torch.linalg.matrix_norm(
            pi / pm[..., None].clamp_min(1e-6) - ti / tm[..., None]
        ).mean().item(),
    })
    if baseline.square().sum() > 1e-12:
        out["inertia_shape_r2"] = (1 - error.square().sum() / baseline.square().sum()).item()
    return out


def shape_probe_metrics(pred, truth, valid):
    """Four groups cross BASE/EE sizes. Report separation of mean unit inertia."""
    out = {}
    group = torch.arange(len(pred), device=pred.device)
    for name, divisor, offset in (("base", 2, 0), ("ee", 1, 10)):
        pm, _, pi = pinocchio_to_inertia(pred[:, offset:offset+10])
        tm, _, ti = pinocchio_to_inertia(truth[:, offset:offset+10])
        large = (group // divisor) % 2 == 1
        loaded = valid & (tm[:, 0] >= 0.05)
        a, b = loaded & ~large, loaded & large
        if not (a.any() and b.any()):
            continue
        def separation(inertia, mass):
            unit = inertia / mass[..., None].clamp_min(1e-6)
            return unit[b].mean(0) - unit[a].mean(0)
        target = separation(ti, tm)
        delta = separation(pi, pm)
        if target.norm() > 1e-8:
            out[name + "/probe_delta_error"] = float((target - delta).norm() / target.norm())
    return out
