"""Project the payload wrench regressor into floating-base and arm equations."""

from __future__ import annotations

import torch

from .payload_regressor import payload_regressor


def rotate_wrench_regressor(regressor_ee: torch.Tensor, rotation_ee_to_world: torch.Tensor) -> torch.Tensor:
    """Rotate a 6x10 EE-frame wrench regressor into the world frame."""
    force = torch.matmul(rotation_ee_to_world, regressor_ee[..., 0:3, :])
    torque = torch.matmul(rotation_ee_to_world, regressor_ee[..., 3:6, :])
    return torch.cat([force, torque], dim=-2)


def project_payload_regressor(jacobian: torch.Tensor, wrench_regressor: torch.Tensor) -> torch.Tensor:
    """Return ``Y_p = J^T Y_W``.

    Args:
        jacobian: Spatial Jacobian, shape ``[..., 6, n_v]``.
        wrench_regressor: Wrench regressor, shape ``[..., 6, 10]``.
    """
    return torch.matmul(jacobian.transpose(-1, -2), wrench_regressor)


def split_floating_base_regressor(
    generalized_regressor: torch.Tensor,
    arm_column_ids: torch.Tensor | list[int],
) -> dict[str, torch.Tensor]:
    """Split ``Y_p`` into base, arm and full generalized blocks.

    Floating-base Jacobians use columns ``[0:6]`` for the unactuated base.
    ``arm_column_ids`` index the six Z1 joints inside the remaining columns.
    """
    if not torch.is_tensor(arm_column_ids):
        arm_column_ids = torch.tensor(arm_column_ids, device=generalized_regressor.device, dtype=torch.long)
    base = generalized_regressor[..., 0:6, :]
    arm = generalized_regressor.index_select(-2, arm_column_ids)
    return {"base": base, "arm": arm, "full": generalized_regressor}


def payload_wrench_regressor_from_motion(ee_motion: torch.Tensor) -> torch.Tensor:
    return payload_regressor(ee_motion[..., 0:3], ee_motion[..., 3:6], ee_motion[..., 6:9], ee_motion[..., 9:12])


def whole_body_payload_regressor(
    ee_motion: torch.Tensor,
    jacobian_world: torch.Tensor,
    rotation_ee_to_world: torch.Tensor,
    arm_column_ids: torch.Tensor | list[int],
) -> dict[str, torch.Tensor]:
    """Build base and arm payload regressors from realized EE motion and Jacobian."""
    wrench_ee = payload_wrench_regressor_from_motion(ee_motion)
    wrench_world = rotate_wrench_regressor(wrench_ee, rotation_ee_to_world)
    generalized = project_payload_regressor(jacobian_world, wrench_world)
    return split_floating_base_regressor(generalized, arm_column_ids)


def dual_regressor(motion: torch.Tensor) -> torch.Tensor:
    """[base wrench in B, arm torques] x [BASE 10, EE 10].

    Omit 12 structurally zero leg rows. The relative translation is B->EE
    expressed in B, and the arm Jacobian is expressed in EE coordinates.
    """
    from ..physics.spatial_inertia import skew

    base = payload_wrench_regressor_from_motion(motion[..., :12])
    ee = payload_wrench_regressor_from_motion(motion[..., 12:24])
    rotation = motion[..., 24:33].unflatten(-1, (3, 3))
    jac = motion[..., 36:72].unflatten(-1, (6, 6))
    rotated = rotate_wrench_regressor(ee, rotation)
    force = rotated[..., :3, :]
    moment = rotated[..., 3:, :] + skew(motion[..., 33:36]) @ force
    base_rows = torch.cat((base, torch.cat((force, moment), -2)), -1)
    arm_rows = torch.cat((torch.zeros_like(base), jac.mT @ ee), -1)
    return torch.cat((base_rows, arm_rows), -2)
