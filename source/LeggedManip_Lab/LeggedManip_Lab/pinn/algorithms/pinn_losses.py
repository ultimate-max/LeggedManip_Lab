"""Losses for hard-constrained payload identification."""

from __future__ import annotations

import torch

from LeggedManip_Lab.pinn.physics.inertia_constraints import pinocchio_to_inertia
from LeggedManip_Lab.pinn.physics.newton_euler import payload_wrench


def _masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim < pred.ndim:
        mask = mask.reshape(mask.shape + (1,) * (pred.ndim - mask.ndim))
    mask = mask.to(dtype=pred.dtype)
    denom = mask.sum().clamp_min(1.0) * pred[0].numel() if pred.ndim > 1 else mask.sum().clamp_min(1.0)
    if pred.ndim > 1:
        denom = mask.expand_as(pred).sum().clamp_min(1.0)
    return ((pred - target) ** 2 * mask).sum() / denom


def pinn_loss(
    pred: dict[str, torch.Tensor],
    true_params: torch.Tensor,
    ee_motion: torch.Tensor,
    prev_params: torch.Tensor,
    smooth_valid: torch.Tensor,
    weights: dict[str, float],
    mass_max: float = 3.0,
    com_max: float | list[float] = 0.1,
    inertia_scale: float = 0.01,
    force_scale: float = 20.0,
    torque_scale: float = 2.0,
    empty_mass_threshold: float = 0.05,
    unit_scale: float = 0.0015133,
    rot_scale: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute identification, Newton-Euler and temporal consistency losses."""
    true_mass, true_com, true_inertia = pinocchio_to_inertia(true_params)
    loaded = true_mass.squeeze(-1) >= empty_mass_threshold

    com_max = true_params.new_tensor(com_max)
    mass_loss = ((pred["mass"] - true_mass) / mass_max).pow(2).mean()
    com_loss = _masked_mse(pred["com"] / com_max, true_com / com_max, loaded)
    inertia_loss = _masked_mse(pred["inertia_com"] / inertia_scale, true_inertia / inertia_scale, loaded)

    linear_acc = ee_motion[..., 0:3].clamp(-80.0, 80.0)
    angular_vel = ee_motion[..., 3:6].clamp(-40.0, 40.0)
    angular_acc = ee_motion[..., 6:9].clamp(-250.0, 250.0)
    gravity = ee_motion[..., 9:12]
    pred_wrench = payload_wrench(
        pred["mass"], pred["com"], pred["inertia_com"], linear_acc, angular_vel, angular_acc, gravity
    )
    true_wrench = payload_wrench(true_mass, true_com, true_inertia, linear_acc, angular_vel, angular_acc, gravity)
    force_loss = ((pred_wrench[..., 0:3] - true_wrench[..., 0:3]) / force_scale).pow(2).mean()
    torque_loss = ((pred_wrench[..., 3:6] - true_wrench[..., 3:6]) / torque_scale).pow(2).mean()

    # Unit inertia supervises geometry independently of the mass head.
    lower = pred["lower"]
    covariance = lower @ lower.mT
    eye = torch.eye(3, device=lower.device, dtype=lower.dtype)
    unit = covariance.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None] * eye - covariance
    unit_ref = true_inertia / true_mass.clamp_min(1e-6).unsqueeze(-1)
    unit_error = torch.nn.functional.smooth_l1_loss(
        unit / unit_scale, unit_ref / unit_scale, reduction="none"
    ).mean((-1, -2))
    unit_loss = (unit_error * loaded).sum() / loaded.sum().clamp_min(1)
    delta = pred["inertia_com"] - true_inertia
    rot_error = (delta @ angular_acc[..., None]).squeeze(-1) + torch.linalg.cross(
        angular_vel, (delta @ angular_vel[..., None]).squeeze(-1)
    )
    rot_mse = _masked_mse(rot_error, torch.zeros_like(rot_error), loaded)
    rot_loss = rot_mse / rot_scale**2

    smooth_mask = smooth_valid.to(dtype=pred["params"].dtype).unsqueeze(-1)
    smooth_denom = smooth_mask.sum().clamp_min(1.0) * pred["params"].shape[-1]
    length = com_max.max()
    scales = torch.cat((mass_max * length.new_ones(1), mass_max * com_max.expand(3),
                        (inertia_scale + mass_max * length.square()).expand(6)))
    smooth_loss = (((pred["params"] - prev_params) / scales).square() * smooth_mask).sum() / smooth_denom

    total = (
        weights["mass"] * mass_loss
        + weights["com"] * com_loss
        + weights["inertia"] * inertia_loss
        + weights["force"] * force_loss
        + weights["torque"] * torque_loss
        + weights.get("unit_inertia", 0.) * unit_loss
        + weights.get("rotational_torque", 0.) * rot_loss
        + weights["smooth"] * smooth_loss
    )
    stats = {
        "total_loss": total.detach(),
        "unit_inertia_loss": unit_loss.detach(),
        "rotational_torque_loss": rot_loss.detach(),
        "rotational_torque_rmse": rot_mse.detach().sqrt(),
        "mass_loss": mass_loss.detach(),
        "com_loss": com_loss.detach(),
        "inertia_loss": inertia_loss.detach(),
        "force_loss": force_loss.detach(),
        "torque_loss": torque_loss.detach(),
        "smooth_loss": smooth_loss.detach(),
        "pred_wrench": pred_wrench.detach(),
        "true_wrench": true_wrench.detach(),
    }
    return total, stats


def dual_loss(pred, batch, cfg, active=("base", "ee")):
    """Branch supervision plus the combined generalized load in the same frame."""
    from ..excitation.whole_body_regressor import dual_regressor

    stats = {}
    total = 0.
    motion = batch["ee_motion"]
    for idx, name in enumerate(("base", "ee")):
        if name not in active:
            continue
        part = slice(10 * idx, 10 * idx + 10)
        physics = cfg["base_physics" if idx == 0 else "physics"]
        loss, values = pinn_loss(
            pred[name], batch["true_params"][:, part], motion[:, idx*12:idx*12+12],
            batch["prev_params"][:, part], batch["smooth_valid"], cfg["loss"],
            mass_max=physics["payload_mass_max"], com_max=physics["payload_com_max"],
            empty_mass_threshold=cfg["physics"]["empty_mass_threshold"],
            **{k: physics[k] for k in ("inertia_scale", "unit_scale", "force_scale", "torque_scale", "rot_scale")},
        )
        total = total + loss
        stats[name] = values
    if len(active) == 2:
        # Simulator labels give the load contribution, not measured external contacts.
        delta = pred["params"] - batch["true_params"]
        residual = (dual_regressor(motion) @ delta[..., None]).squeeze(-1)
        base, ee = cfg["base_physics"], cfg["physics"]
        scale = residual.new_tensor([base["force_scale"]]*3 + [base["torque_scale"]]*3 + [ee["torque_scale"]]*6)
        whole = torch.nn.functional.smooth_l1_loss(residual / scale, torch.zeros_like(residual))
        total = total + cfg["loss"]["whole_body"] * whole
        stats["whole_body_loss"] = whole.detach()
    return total, stats
