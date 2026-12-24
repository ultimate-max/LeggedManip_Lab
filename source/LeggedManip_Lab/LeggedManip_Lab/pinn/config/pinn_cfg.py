"""Default configuration for B2-Z1 payload identification."""

from __future__ import annotations

ROBOT_CFG = {
    "num_leg_joints": 12,
    "num_arm_joints": 6,
    "num_actuated_joints": 18,
    "num_generalized_velocities": 24,
    "base_link": "base",
    "ee_link": "end_effector",
    "leg_joint_names": [
        "FR_hip_joint",
        "FR_thigh_joint",
        "FR_calf_joint",
        "FL_hip_joint",
        "FL_thigh_joint",
        "FL_calf_joint",
        "RR_hip_joint",
        "RR_thigh_joint",
        "RR_calf_joint",
        "RL_hip_joint",
        "RL_thigh_joint",
        "RL_calf_joint",
    ],
    "arm_joint_names": [
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
    ],
    "foot_body_names": ["FR_foot", "FL_foot", "RR_foot", "RL_foot"],
}

ROBOT_CFG["actuated_joint_names"] = ROBOT_CFG["leg_joint_names"] + ROBOT_CFG["arm_joint_names"]

PINN_CFG = {
    "enabled": True,
    "history": {
        "length": 100, "base_stride": 4, "ee_length": 50,
        "observation_dim": 88,
    },
    "encoder": {
        "type": "gru",
        "hidden_dim": 128,
        "num_layers": 1,
        "latent_dim": 32,
    },
    "decoder": {
        "hidden_dims": [64, 64],
        "activation": "silu",
        "output_dim": 10,
    },
    "physics": {
        "type": "hard_constraint",
        "inertia_parameterization": "pseudo_inertia",
        "payload_mass_max": 3.0,
        "payload_com_max": [0.1, 0.1, 0.1],
        "empty_mass_threshold": 0.05,
        "inertia_eps": 1.0e-6,
        "inertia_scale": 0.01, "unit_scale": 0.0015133, "rot_scale": 0.1,
        "force_scale": 20.0, "torque_scale": 2.0,
    },
    "domain_randomization": {
        "payload_mass": {"enabled": True, "range": [0.0, 2.0]},
        "payload_com": {"enabled": True, "range": [-0.1, 0.1]},
        "payload_inertia": {"enabled": True, "geometric_sampling": True},
        "base_payload": {
            "mass_range": [0.0, 20.0], "empty_probability": 0.15,
            "com_min": [-0.25, -0.15, 0.10], "com_max": [0.25, 0.15, 0.35],
            "size_min": [0.15, 0.10, 0.08], "size_max": [0.50, 0.30, 0.30],
        },
        "ee_empty_probability": 0.15,
    },
    "base_physics": {
        "payload_mass_max": 25.0, "payload_com_max": [0.30, 0.20, 0.40],
        "inertia_scale": 0.25, "unit_scale": 0.012, "force_scale": 200.0,
        "torque_scale": 40.0, "rot_scale": 1.0,
    },
    "optimizer": {
        "type": "adamw",
        "learning_rate": 0.001,
        "weight_decay": 0.00001,
        "max_grad_norm": 1.0,
    },
    "training": {
        "batch_size": 1024,
        "updates_per_iteration": 4,
        "replay_capacity": 32000,
        "warmup_iterations": 500,
        "transition_iterations": 1500,
    },
    "loss": {
        "mass": 1.0,
        "com": 1.0,
        "inertia": 0.5,
        "force": 1.0,
        "torque": 1.0,
        "smooth": 0.01,
        "unit_inertia": 0.1, "rotational_torque": 0.1, "whole_body": 0.2,
    },
    "policy": {
        "use_estimated_params": False,
        "stop_gradient": True,
        "param_dim": 20,
    },
    "validation": {
        "held_out_env_ratio": 0.2,
        "shape_probe_envs": 64,
    },
    "excitation": {
        "enabled": True,
        "amplitude": [0.10, 0.35],
        "frequency": [0.2, 1.0],
        "harmonics": 3,
        "action_scale": 0.25,
        "information": {
            "enabled": True,
            "window_length": 20,
            "long_horizon": 250,
            "regularization": 1.0e-6,
            "max_logged_envs": 256,
        },
        "command_layer": {
            "enabled": False,
            "mode": "mixed",
            "trajectory": {"duration": 10.0, "transition_time": 1.0},
            "static_pose": {"probability": 0.15, "hold_time": 1.0},
            "lissajous": {
                "probability": 0.20,
                "amplitude": [0.08, 0.12, 0.06],
                "frequency": [0.20, 0.30, 0.40],
            },
            "orientation": {
                "probability": 0.20,
                "amplitude_deg": [20.0, 25.0, 20.0],
                "frequency": [0.35, 0.45, 0.55],
            },
            "fourier": {
                "probability": 0.25,
                "harmonics": 4,
                "fundamental_frequency": 0.15,
            },
            "coupled_motion": {"probability": 0.20},
            "information": {
                "enabled": True,
                "criterion": "logdet",
                "regularization": 1.0e-6,
                "window_length": 20,
                "normalize_parameters": True,
            },
            "optimization": {
                "enabled": False,
                "algorithm": "cem",
                "elite_ratio": 0.10,
            },
        },
    },
    "curriculum": {
        "enabled": True,
        "stable_iterations": 300,
        "timeout_min": 0.99,
        "ee_pos_max": 0.10,
        # name, minimum iterations, maximum iterations, BASE cap (kg), EE enabled
        "payload_stages": [
            ["nominal", 100, 500, 0.0, False],
            ["ee_only", 3000, 8000, 0.0, True],
            ["base_light", 500, 1500, 5.0, False],
            ["base_dynamic", 1000, 2500, 10.0, False],
            ["dual", 1500, 4000, 10.0, True],
            ["dual_heavy", 1500, 5000, 20.0, True],
        ],
        "loco": {
            "min_iterations": 3000,
            "max_iterations": 8000,
            "command": "random",
            "joint_pe": True,
        },
        "excitation": {
            "min_iterations": 1500,
            "max_iterations": 5000,
            "command": "mixed",
            "joint_pe": True,
        },
        "identification": {
            "iterations": 5000,
            "command": "mixed",
            "joint_pe": True,
        },
    },
    "rewards": {
        "action_rate_l2": -0.002,
        "dof_acc_l2": -5.0e-8,
        "arm_deviation": -0.02,
    },
    "export": {
        "onnx": True,
        "torchscript": True,
    },
    "obs_scales": {
        "lin_vel": 2.0,
        "ang_vel": 0.25,
        "joint_vel": 0.05,
        "torque": 0.05,
        "ee_vel": 1.0,
    },
}
