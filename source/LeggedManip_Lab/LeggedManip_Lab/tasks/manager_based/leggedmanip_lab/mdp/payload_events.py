"""Randomize independent rigid payloads on the B2 base and Z1 end effector."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from LeggedManip_Lab.pinn.config.pinn_cfg import PINN_CFG, ROBOT_CFG
from LeggedManip_Lab.pinn.physics.payload_dynamics import (
    merge_inertial_parameters,
    sample_base_payload,
    shape_probe,
    sample_payload_inertial_parameters,
)
from LeggedManip_Lab.pinn.physics.spatial_inertia import inertia_matrix_to_vector, inertia_vector_to_matrix

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import EventTermCfg


def _ensure_payload_buffers(env: ManagerBasedEnv, num_bodies: int) -> None:
    if hasattr(env, "payload_params"):
        return
    device = env.device
    env.payload_mass = torch.zeros(env.num_envs, 1, device=device)
    env.payload_com = torch.zeros(env.num_envs, 3, device=device)
    env.payload_inertia = torch.zeros(env.num_envs, 3, 3, device=device)
    env.payload_params = torch.zeros(env.num_envs, 10, device=device)
    env.base_payload_params = torch.zeros_like(env.payload_params)
    env.payload_empty = torch.ones(env.num_envs, dtype=torch.bool, device=device)
    env.ee_merged_mass = torch.zeros(env.num_envs, device=device)
    env.ee_merged_com = torch.zeros(env.num_envs, 3, device=device)
    env.ee_body_id = None
    env.payload_num_bodies = num_bodies


class randomize_end_effector_payload(ManagerTermBase):
    """Attach a randomized rigid payload to the end effector by merging inertial parameters."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.asset: Articulation = env.scene[self.asset_cfg.name]
        _ensure_payload_buffers(env, self.asset.num_bodies)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        mass_range: tuple[float, float] = (0.0, 2.0),
        com_range: tuple[float, float] = (-0.1, 0.1),
        empty_mass_threshold: float = 0.05,
    ):
        asset: Articulation = env.scene[asset_cfg.name]
        _ensure_payload_buffers(env, asset.num_bodies)

        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        env_ids = env_ids.to(device=env.device, dtype=torch.long)

        body_ids, _ = asset.find_bodies(ROBOT_CFG["ee_link"])
        if len(body_ids) == 0:
            raise RuntimeError(f"End-effector body '{ROBOT_CFG['ee_link']}' was not found.")
        ee_id = int(body_ids[0])
        env.ee_body_id = ee_id

        masses = asset.root_physx_view.get_masses().clone()
        coms = asset.root_physx_view.get_coms().clone()
        inertias = asset.root_physx_view.get_inertias().clone()
        view_device = masses.device
        env_ids_view = env_ids.to(device=view_device)

        base_id = int(asset.find_bodies("base")[0][0])
        if not hasattr(env, "payload_nominal"):
            # Snapshot after startup randomization, before either payload is added.
            env.payload_nominal = {
                idx: tuple(t[:, idx].clone() for t in (masses, coms, inertias))
                for idx in (base_id, ee_id)
            }

        dr = getattr(env, "payload_dr", PINN_CFG["domain_randomization"])
        if hasattr(env, "payload_dr"):
            mass_range = tuple(dr["payload_mass"]["range"])
            com_range = tuple(dr["payload_com"]["range"])
        base_cfg = dr["base_payload"]
        cap, enable_ee = getattr(env, "payload_stage", (base_cfg["mass_range"][1], True))
        base = sample_base_payload(env_ids.numel(), env.device, base_cfg, cap, empty_mass_threshold)
        sample = sample_payload_inertial_parameters(
            env_ids.numel(), env.device, mass_range if enable_ee else (0., 0.),
            com_range, empty_mass_threshold,
        )
        empty = torch.rand_like(sample["mass"][:, 0]) < dr["ee_empty_probability"]
        for key in ("mass", "com", "inertia_com", "params"):
            sample[key][empty] = 0
        sample["empty"] |= empty

        start = getattr(env, "shape_probe_start", env.num_envs)
        if start < env.num_envs:
            shape_probe(base, env_ids, start, True, min(4., cap, base_cfg["mass_range"][1]))
            shape_probe(sample, env_ids, start, False, min(1., mass_range[1]) if enable_ee else 0.)

        for idx, payload in ((base_id, base), (ee_id, sample)):
            mass, pose, inertia = (t[env_ids_view].to(env.device) for t in env.payload_nominal[idx])
            merged_mass, merged_com, merged_inertia = merge_inertial_parameters(
                mass, pose[:, :3], inertia_vector_to_matrix(inertia),
                payload["mass"], payload["com"], payload["inertia_com"],
            )
            masses[env_ids_view, idx] = merged_mass.to(masses)
            coms[env_ids_view, idx, :3] = merged_com.to(coms)
            inertias[env_ids_view, idx] = inertia_matrix_to_vector(merged_inertia).to(inertias)

        view_ids = env_ids_view.to(dtype=torch.int32)
        asset.root_physx_view.set_masses(masses, view_ids)
        asset.root_physx_view.set_coms(coms, view_ids)
        asset.root_physx_view.set_inertias(inertias, view_ids)

        env.base_payload_params[env_ids] = base["params"]
        env.payload_mass[env_ids] = sample["mass"]
        env.payload_com[env_ids] = sample["com"]
        env.payload_inertia[env_ids] = sample["inertia_com"]
        env.payload_params[env_ids] = sample["params"]
        env.payload_empty[env_ids] = sample["empty"]
        env.ee_merged_mass[env_ids] = merged_mass
        env.ee_merged_com[env_ids] = merged_com


def payload_privileged_params(env: ManagerBasedEnv) -> torch.Tensor:
    """Return the ground-truth payload Pinocchio parameters."""
    if not hasattr(env, "payload_params"):
        return torch.zeros(env.num_envs, 10, device=env.device)
    return env.payload_params
