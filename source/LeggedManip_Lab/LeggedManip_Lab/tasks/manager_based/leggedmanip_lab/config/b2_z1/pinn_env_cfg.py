# Copyright (c) 2025-2026, Junjie Zhu.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from LeggedManip_Lab.assets.b2_z1.b2_z1_articulation_cfg import B2_Z1_CFG
from LeggedManip_Lab.pinn.config.pinn_cfg import PINN_CFG, ROBOT_CFG
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.leggedmanip_lab_env_cfg import ObservationsCfg
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.excitation_command import (
    ExcitationBodyPoseCommand,
    ExcitationVelocityCommand,
)

from ... import mdp
from .flat_env_cfg import B2Z1FlatEnvCfg, B2Z1FlatEnvCfg_PLAY
from .wbc_env_cfg import B2Z1WBCEnvCfg, B2Z1WBCEnvCfg_PLAY


def _pinn_robot_cfg():
    robot_cfg = B2_Z1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    robot_cfg.spawn.rigid_props.retain_accelerations = True
    return robot_cfg


@configclass
class PinnObservationsCfg(ObservationsCfg):
    """Original policy/critic groups plus PINN, privileged and motion groups."""

    @configclass
    class PinnCfg(ObsGroup):
        dynamics = ObsTerm(
            func=mdp.pinn_dynamics_observation,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=ROBOT_CFG["foot_body_names"], preserve_order=True
                ),
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        payload = ObsTerm(func=mdp.privileged_payload_params)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class MotionCfg(ObsGroup):
        motion = ObsTerm(func=mdp.dual_motion)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class EstimatedCfg(ObsGroup):
        params = ObsTerm(func=mdp.zero_estimated_params)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class BaseLabelCfg(ObsGroup):
        params = ObsTerm(func=mdp.base_payload_params)

    base_label: BaseLabelCfg = BaseLabelCfg()
    pinn: PinnCfg = PinnCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()
    pinn_dyn: MotionCfg = MotionCfg()
    pinn_est: EstimatedCfg = EstimatedCfg()


def _apply_pinn_excitation_commands(cfg) -> None:
    """Give the PINN task richer EE motion without changing the original baselines."""
    cfg.commands.ee_pose.resampling_time_range = (2.0, 4.0)
    if hasattr(cfg.commands.ee_pose, "limit_ranges"):
        cfg.commands.ee_pose.limit_ranges.roll = (-0.60, 0.60)
        cfg.commands.ee_pose.limit_ranges.pitch = (-0.50, 0.50)
        cfg.commands.ee_pose.limit_ranges.yaw = (-0.60, 0.60)
        cfg.commands.ee_pose.ranges.roll = (-0.30, 0.30)
        cfg.commands.ee_pose.ranges.pitch = (-0.25, 0.25)
        cfg.commands.ee_pose.ranges.yaw = (-0.30, 0.30)
    command_layer = PINN_CFG.get("excitation", {}).get("command_layer", {})
    curriculum = PINN_CFG.get("curriculum", {})
    # PINN tasks always use switchable commands so one run can move from
    # random loco-manipulation to excitation tracking without recreating the env.
    cfg.commands.ee_pose.class_type = ExcitationBodyPoseCommand
    cfg.commands.base_velocity.class_type = ExcitationVelocityCommand
    if curriculum.get("enabled", False) or not command_layer.get("enabled", False):
        cfg.commands.ee_pose.resampling_time_range = (2.0, 4.0)
        cfg.commands.base_velocity.resampling_time_range = (10.0, 10.0)
    else:
        cfg.commands.ee_pose.resampling_time_range = (1.0e6, 1.0e6)
        cfg.commands.base_velocity.resampling_time_range = (1.0e6, 1.0e6)


def _apply_pinn_rewards(cfg) -> None:
    """Keep some smoothness, but leave more acceleration for payload identification."""
    reward_cfg = PINN_CFG.get("rewards", {})
    if "action_rate_l2" in reward_cfg:
        cfg.rewards.action_rate_l2.weight = float(reward_cfg["action_rate_l2"])
    if "dof_acc_l2" in reward_cfg:
        cfg.rewards.dof_acc_l2.weight = float(reward_cfg["dof_acc_l2"])
    if "arm_deviation" in reward_cfg:
        cfg.rewards.arm_deviation.weight = float(reward_cfg["arm_deviation"])


def _apply_pinn_env(cfg) -> None:
    cfg.scene.robot = _pinn_robot_cfg()
    cfg.observations = PinnObservationsCfg()
    _apply_pinn_excitation_commands(cfg)
    _apply_pinn_rewards(cfg)
    # Keep the two target bodies nominal. Independent link perturbations otherwise
    # change their inertia without changing either supervision label.
    cfg.events.add_mass = None
    cfg.events.base_com = None
    cfg.events.randomize_rigid_body_inertia = None
    cfg.events.randomize_payload = EventTerm(
        func=mdp.randomize_end_effector_payload,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=ROBOT_CFG["ee_link"]),
            "mass_range": tuple(PINN_CFG["domain_randomization"]["payload_mass"]["range"]),
            "com_range": tuple(PINN_CFG["domain_randomization"]["payload_com"]["range"]),
            "empty_mass_threshold": PINN_CFG["physics"]["empty_mass_threshold"],
        },
    )


@configclass
class B2Z1FlatPinnEnvCfg(B2Z1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_pinn_env(self)


@configclass
class B2Z1FlatPinnEnvCfg_PLAY(B2Z1FlatEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _apply_pinn_env(self)
        self.observations.policy.enable_corruption = False


@configclass
class B2Z1WBCPinnEnvCfg(B2Z1WBCEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_pinn_env(self)


@configclass
class B2Z1WBCPinnEnvCfg_PLAY(B2Z1WBCEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _apply_pinn_env(self)
        self.observations.policy.enable_corruption = False
