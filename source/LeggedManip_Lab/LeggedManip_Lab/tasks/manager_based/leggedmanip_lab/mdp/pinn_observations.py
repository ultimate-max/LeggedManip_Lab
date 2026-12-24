"""Observations used by the hard-constrained payload PINN."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse

from LeggedManip_Lab.pinn.config.pinn_cfg import PINN_CFG, ROBOT_CFG
from LeggedManip_Lab.pinn.physics.newton_euler import origin_acceleration_from_com

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


def _ee_index(asset: Articulation) -> int:
    body_ids, _ = asset.find_bodies(ROBOT_CFG["ee_link"])
    return int(body_ids[0])


def _joint_ids(asset: Articulation) -> list[int]:
    joint_ids, _ = asset.find_joints(ROBOT_CFG["actuated_joint_names"], preserve_order=True)
    return joint_ids


def pinn_dynamics_observation(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg(
        "contact_forces", body_names=ROBOT_CFG["foot_body_names"], preserve_order=True
    ),
) -> torch.Tensor:
    """Build the 88-D proprioceptive observation used by the PINN."""
    asset: Articulation = env.scene[asset_cfg.name]
    scales = PINN_CFG["obs_scales"]
    joint_ids = _joint_ids(asset)
    ee_id = _ee_index(asset)

    gravity = asset.data.projected_gravity_b
    lin_vel = asset.data.root_lin_vel_b * scales["lin_vel"]
    ang_vel = asset.data.root_ang_vel_b * scales["ang_vel"]
    joint_pos = asset.data.joint_pos[:, joint_ids]
    joint_vel = asset.data.joint_vel[:, joint_ids] * scales["joint_vel"]
    torque = asset.data.applied_torque[:, joint_ids] * scales["torque"]

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_force = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1)
    contact = (contact_force > 1.0).to(dtype=gravity.dtype)

    base_pos = asset.data.root_pos_w
    base_quat = asset.data.root_quat_w
    ee_pos = asset.data.body_pos_w[:, ee_id]
    ee_vel = asset.data.body_link_lin_vel_w[:, ee_id]
    rel_pos_w = ee_pos - base_pos
    rel_pos = quat_apply_inverse(base_quat, rel_pos_w)
    rel_vel = quat_apply_inverse(base_quat, ee_vel - asset.data.root_lin_vel_w) * scales["ee_vel"]

    return torch.cat(
        [
            gravity,
            lin_vel,
            ang_vel,
            joint_pos,
            joint_vel,
            torque,
            contact,
            rel_pos,
            rel_vel,
            quat_apply_inverse(asset.data.body_quat_w[:, ee_id], asset.data.body_ang_vel_w[:, ee_id]) * 0.25,
            # Continuous support forces disambiguate base mass from contact state.
            quat_apply_inverse(base_quat[:, None, :].expand(-1, 4, -1),
                               contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]).flatten(1) / 250.,

        ],
        dim=-1,
    )


def privileged_payload_params(env: ManagerBasedEnv) -> torch.Tensor:
    """Ground-truth payload parameters. Critic / PINN labels only."""
    if not hasattr(env, "payload_params"):
        return torch.zeros(env.num_envs, 10, device=env.device)
    return env.payload_params


def base_payload_params(env: ManagerBasedEnv) -> torch.Tensor:
    if hasattr(env, "base_payload_params"):
        return env.base_payload_params
    return torch.zeros(env.num_envs, 10, device=env.device)


def pinn_end_effector_motion(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """End-effector origin motion and gravity expressed in the EE frame.

    Layout: ``[a_O(3), omega(3), alpha(3), gravity(3)]``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return _body_motion(env, asset, _ee_index(asset))


def _body_motion(env, asset, ee_id):
    ee_quat = asset.data.body_quat_w[:, ee_id]
    omega_w = asset.data.body_ang_vel_w[:, ee_id]
    alpha_w = asset.data.body_ang_acc_w[:, ee_id]
    com_acc_w = asset.data.body_com_lin_acc_w[:, ee_id]
    com_b = asset.data.body_com_pos_b[:, ee_id]
    rotation = matrix_from_quat(ee_quat)
    com_w = torch.matmul(rotation, com_b.unsqueeze(-1)).squeeze(-1)

    omega = quat_apply_inverse(ee_quat, omega_w)
    alpha = quat_apply_inverse(ee_quat, alpha_w)
    com_acc = quat_apply_inverse(ee_quat, com_acc_w)
    com = quat_apply_inverse(ee_quat, com_w)
    linear_acc = origin_acceleration_from_com(com_acc, omega, alpha, com)
    gravity_w = torch.zeros(env.num_envs, 3, device=env.device, dtype=ee_quat.dtype)
    gravity_w[:, 2] = -9.81
    gravity = quat_apply_inverse(ee_quat, gravity_w)
    return torch.cat([linear_acc, omega, alpha, gravity], dim=-1)


def zero_estimated_params(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Placeholder group overwritten by the joint-training runner."""
    return torch.zeros(env.num_envs, 20, device=env.device)


def collect_identification_features(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> dict[str, torch.Tensor]:
    """Collect realized EE motion, Jacobian and arm velocity for identifiability metrics."""
    asset: Articulation = env.scene[asset_cfg.name]
    ee_id = _ee_index(asset)
    arm_ids, _ = asset.find_joints(ROBOT_CFG["arm_joint_names"], preserve_order=True)
    jacobians = asset.root_physx_view.get_jacobians()
    body_idx = ee_id if not asset.is_fixed_base else ee_id - 1
    jacobian = jacobians[:, body_idx]
    rotation = matrix_from_quat(asset.data.body_quat_w[:, ee_id])
    arm_column_ids = torch.tensor(
        [joint_id + (0 if asset.is_fixed_base else 6) for joint_id in arm_ids],
        device=asset.device,
        dtype=torch.long,
    )
    return {
        "ee_motion": pinn_end_effector_motion(env, asset_cfg),
        "jacobian": jacobian,
        "rotation": rotation,
        "arm_vel": asset.data.joint_vel[:, arm_ids],
        "arm_column_ids": arm_column_ids,
        "contact_forces": _foot_contact_forces(env),
    }


def _foot_contact_forces(env: ManagerBasedEnv) -> torch.Tensor:
    sensor = env.scene.sensors["contact_forces"]
    name_to_index = {name: index for index, name in enumerate(sensor.body_names)}
    foot_ids = [name_to_index[name] for name in ROBOT_CFG["foot_body_names"]]
    return sensor.data.net_forces_w[:, foot_ids, :]


def dual_motion(env: ManagerBasedEnv) -> torch.Tensor:
    """Training-only kinematics. No accelerations or labels enter the actor."""
    asset = env.scene["robot"]
    base = int(asset.find_bodies("base")[0][0])
    ee = _ee_index(asset)
    rb = matrix_from_quat(asset.data.body_quat_w[:, base])
    re = matrix_from_quat(asset.data.body_quat_w[:, ee])
    offset = asset.data.body_pos_w[:, ee] - asset.data.body_pos_w[:, base]
    arm_ids, _ = asset.find_joints(ROBOT_CFG["arm_joint_names"], preserve_order=True)
    jac = asset.root_physx_view.get_jacobians()[:, ee, :, :]
    arm = jac[:, :, [j + 6 for j in arm_ids]]
    arm_local = torch.cat((re.mT @ arm[:, :3], re.mT @ arm[:, 3:]), dim=1)
    return torch.cat((
        _body_motion(env, asset, base), _body_motion(env, asset, ee),
        (rb.mT @ re).flatten(1), (rb.mT @ offset.unsqueeze(-1)).squeeze(-1),
        arm_local.flatten(1),
    ), dim=-1)
