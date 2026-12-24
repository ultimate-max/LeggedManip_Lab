# Copyright (c) 2025-2026, Junjie Zhu.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from copy import deepcopy

from isaaclab.utils import configclass

from LeggedManip_Lab.pinn.config.pinn_cfg import PINN_CFG

from .rsl_rl_ppo_cfg import B2Z1FlatPPORunnerCfg, B2Z1WBCPPORunnerCfg


@configclass
class B2Z1FlatPinnPPORunnerCfg(B2Z1FlatPPORunnerCfg):
    class_name: str = "PinnOnPolicyRunner"
    experiment_name: str = "b2_z1_flat_pinn"
    max_iterations: int = 5000
    save_interval: int = 500
    obs_groups: dict = {
        "actor": ["policy"],
        "critic": ["critic", "privileged"],
    }
    pinn: dict = None

    def __post_init__(self):
        self.pinn = deepcopy(PINN_CFG)


@configclass
class B2Z1WBCPinnPPORunnerCfg(B2Z1WBCPPORunnerCfg):
    class_name: str = "PinnOnPolicyRunner"
    experiment_name: str = "b2_z1_wbc_pinn"
    max_iterations: int = 5000
    save_interval: int = 500
    obs_groups: dict = {
        "actor": ["policy"],
        "critic": ["critic", "privileged"],
    }
    pinn: dict = None

    def __post_init__(self):
        self.pinn = deepcopy(PINN_CFG)
