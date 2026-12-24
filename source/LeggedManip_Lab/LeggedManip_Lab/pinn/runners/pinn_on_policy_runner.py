"""Joint PPO and hard-constrained PINN training runner."""

from __future__ import annotations

import os
import time

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import check_nan, resolve_callable
from rsl_rl.utils.logger import Logger
from tensordict import TensorDict

from LeggedManip_Lab.pinn.algorithms.pinn_trainer import PinnTrainer
from LeggedManip_Lab.pinn.config.pinn_cfg import PINN_CFG
from LeggedManip_Lab.pinn.excitation.excitation_curriculum import ExcitationCurriculum
from LeggedManip_Lab.pinn.excitation.identifiability import IdentifiabilityMonitor
from LeggedManip_Lab.pinn.models.dual_pinn import DualPinn
from LeggedManip_Lab.pinn.storage.history_buffer import HistoryBuffer
from LeggedManip_Lab.pinn.utils.metrics import shape_probe_metrics
from LeggedManip_Lab.pinn.utils.excitation import ArmPersistentExcitation
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.excitation_command import apply_command_mode
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.pinn_observations import (
    collect_identification_features,
)


class PinnVecEnvAdapter:
    """Keep PINN history in sync. Actor observations stay unchanged."""

    def __init__(self, env: VecEnv, history: HistoryBuffer, device: str) -> None:
        self.env = env
        self.history = history
        self.device = device
        self.beta = 0.0
        self.pinn: DualPinn | None = None
        self.last_params = torch.zeros(env.num_envs, 20, device=device)
        self.previous_params = self.last_params
        self.prev_valid = torch.zeros(env.num_envs, dtype=torch.bool, device=device)

    def __getattr__(self, name: str):
        return getattr(self.env, name)

    def set_pinn(self, pinn: DualPinn) -> None:
        self.pinn = pinn

    def _augment(self, obs: TensorDict) -> TensorDict:
        obs = obs.clone()
        if "pinn" in obs.keys():
            if not self.history._initialized:
                self.history.update(obs["pinn"])
        if self.pinn is None:
            estimated = torch.zeros(self.env.num_envs, 20, device=obs.device)
        else:
            with torch.no_grad():
                estimated = self.pinn.predict_params(self.history.get())
        self.last_params = estimated.detach()
        # Keep the placeholder group for logging / export, but do not feed it to the actor.
        obs["pinn_est"] = torch.zeros_like(estimated)
        return obs

    def get_observations(self) -> TensorDict:
        return self._augment(self.env.get_observations())

    def reset(self):
        obs, extras = self.env.reset()
        self.history.reset(obs=obs["pinn"])
        self.history._initialized = True
        self.prev_valid.zero_()
        return self._augment(obs), extras

    def step(self, actions: torch.Tensor):
        obs, rewards, dones, extras = self.env.step(actions)
        self.previous_params = self.last_params
        previous_valid = self.history.valid_mask()
        self.history.update(obs["pinn"], dones)
        done_mask = dones.reshape(-1) > 0
        self.prev_valid = previous_valid & (~done_mask)
        return self._augment(obs), rewards, dones, extras

    def close(self):
        return self.env.close()


class PinnOnPolicyRunner(OnPolicyRunner):
    """On-policy runner that jointly trains PPO and a payload PINN."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        self.env_raw = env
        self.cfg = train_cfg
        self.device = device
        self.pinn_cfg = train_cfg.get("pinn") or PINN_CFG

        self._configure_multi_gpu()

        history_cfg = self.pinn_cfg["history"]
        self.history = HistoryBuffer(
            num_envs=env.num_envs,
            history_length=history_cfg["length"],
            obs_dim=history_cfg["observation_dim"],
            device=device,
        )
        self.pinn = DualPinn(self.pinn_cfg).to(device)
        self.pinn.eval()
        self.pinn_trainer = PinnTrainer(self.pinn, self.pinn_cfg, device)

        held_out_ratio = float(self.pinn_cfg.get("validation", {}).get("held_out_env_ratio", 0.2))
        num_val = max(1, int(env.num_envs * held_out_ratio)) if env.num_envs > 1 else 0
        self.val_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
        if num_val > 0:
            self.val_mask[-num_val:] = True
        self.train_mask = ~self.val_mask
        probes = min(self.pinn_cfg["validation"]["shape_probe_envs"], num_val // 2) // 4 * 4
        self.probe_start = env.num_envs - probes
        self.val_mask[self.probe_start:] = False
        env.unwrapped.shape_probe_start = self.probe_start

        excitation_cfg = self.pinn_cfg.get("excitation", {})
        curriculum_cfg = self.pinn_cfg.get("curriculum", {})
        self.curriculum = ExcitationCurriculum(curriculum_cfg) if curriculum_cfg.get("enabled", False) else None
        command_layer_enabled = bool(excitation_cfg.get("command_layer", {}).get("enabled", False))
        self.excitation = None
        if excitation_cfg.get("enabled", False):
            self.excitation = ArmPersistentExcitation(
                num_envs=env.num_envs,
                device=device,
                action_scale=excitation_cfg.get("action_scale", 0.25),
                amplitude_range=tuple(excitation_cfg.get("amplitude", (0.10, 0.35))),
                frequency_range=tuple(excitation_cfg.get("frequency", (0.2, 1.0))),
                harmonics=int(excitation_cfg.get("harmonics", 3)),
            )
        self.use_joint_pe = self.excitation is not None and (
            self.curriculum.stage.joint_pe if self.curriculum is not None else not command_layer_enabled
        )
        self.freeze_policy = bool(self.curriculum.stage.freeze_policy) if self.curriculum is not None else False

        info_cfg = excitation_cfg.get("information") or excitation_cfg.get("command_layer", {}).get("information", {})
        self.identifiability = None
        if info_cfg.get("enabled", True):
            self.identifiability = IdentifiabilityMonitor(
                num_envs=env.num_envs,
                device=device,
                window_length=int(info_cfg.get("window_length", self.pinn_cfg["history"]["length"])),
                long_horizon=int(info_cfg.get("long_horizon", 250)),
                max_envs=int(info_cfg.get("max_logged_envs", 256)),
                regularization=float(info_cfg.get("regularization", 1.0e-6)),
            )

        self.env = PinnVecEnvAdapter(env, self.history, device)
        self.env.set_pinn(self.pinn)
        self.env.unwrapped.payload_dr = self.pinn_cfg["domain_randomization"]
        self.stage_ready = torch.ones(env.num_envs, device=device, dtype=torch.bool)

        obs = self.env.get_observations()
        alg_class: type[PPO] = resolve_callable(self.cfg["algorithm"]["class_name"])  # type: ignore
        self.alg = alg_class.construct_algorithm(obs, self.env, self.cfg, self.device)

        self.logger = Logger(
            log_dir=log_dir,
            cfg=self.cfg,
            env_cfg=self.env.cfg,
            num_envs=self.env.num_envs,
            is_distributed=self.is_distributed,
            gpu_world_size=self.gpu_world_size,
            gpu_global_rank=self.gpu_global_rank,
            device=self.device,
        )
        self.current_learning_iteration = 0
        if self.curriculum is not None:
            self._apply_curriculum_stage(self.curriculum.stage)

    def _unwrapped_env(self):
        env = self.env
        return getattr(env, "unwrapped", env)

    def _apply_curriculum_stage(self, stage) -> None:
        self.use_joint_pe = bool(stage.joint_pe) and self.excitation is not None
        self.freeze_policy = bool(stage.freeze_policy)
        env = self._unwrapped_env()
        if stage.base_cap is not None and getattr(env, "payload_stage", None) != (stage.base_cap, stage.enable_ee):
            env.payload_stage = (stage.base_cap, stage.enable_ee)
            active = tuple(k for k, use in (("base", stage.base_cap > 0), ("ee", stage.enable_ee)) if use)
            self.pinn_trainer.set_active(active)
            # Change the body only on its next natural reset, never mid-episode.
            self.stage_ready.zero_()
        apply_command_mode(env, stage.command)
        if self.freeze_policy:
            self.alg.eval_mode()
        else:
            self.alg.train_mode()
        print(
            "[CURRICULUM] "
            f"stage={stage.name} command={stage.command} "
            f"freeze_policy={int(stage.freeze_policy)} joint_pe={int(self.use_joint_pe)}"
        )

    def _mean_ee_position_error(self) -> float | None:
        try:
            pose_term = self._unwrapped_env().command_manager.get_term("ee_pose")
            error = pose_term.metrics.get("position_error")
            if error is None:
                return None
            return float(error.mean().item())
        except Exception:
            return None

    def _timeout_rate(self, extras: dict, dones: torch.Tensor) -> float | None:
        done_mask = dones.reshape(-1) > 0
        if not bool(done_mask.any()):
            return None
        time_outs = extras.get("time_outs") if isinstance(extras, dict) else None
        if time_outs is None:
            return None
        finished = time_outs.reshape(-1)[done_mask]
        if finished.numel() == 0:
            return None
        return float(finished.float().mean().item())

    def _logged_metric(self, extras: dict, key: str) -> float | None:
        log = extras.get("log") if isinstance(extras, dict) else None
        if not isinstance(log, dict) or key not in log:
            return None
        value = log[key]
        if torch.is_tensor(value):
            if value.numel() == 0:
                return None
            return float(value.detach().float().mean().item())
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _beta(self, iteration: int) -> float:
        if not self.pinn_cfg.get("policy", {}).get("use_estimated_params", False):
            return 0.0
        warmup = self.pinn_cfg["training"]["warmup_iterations"]
        transition = max(1, self.pinn_cfg["training"]["transition_iterations"])
        return float(min(max((iteration - warmup) / transition, 0.0), 1.0))

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        # The wrapper may have reset before the checkpoint/stage was selected.
        self.env.reset()
        self.stage_ready.fill_(True)
        if init_at_random_ep_len:
            self.env_raw.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs = self.env.get_observations().to(self.device)
        if self.freeze_policy:
            self.alg.eval_mode()
        else:
            self.alg.train_mode()
        self.pinn.eval()

        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        self.logger.init_logging_writer()

        start_it = self.current_learning_iteration
        total_it = start_it + num_learning_iterations
        for it in range(start_it, total_it):
            if self.curriculum is not None and self.curriculum.finished:
                break
            self.env.beta = self._beta(it)
            start = time.time()
            ee_errors: list[float] = []
            timeout_rates: list[float] = []
            logged_ee_errors: list[float] = []
            logged_timeout_rates: list[float] = []
            with torch.inference_mode():
                for _ in range(self.cfg["num_steps_per_env"]):
                    history = self.history.get().clone()
                    valid_mask = self.history.valid_mask() & self.stage_ready
                    true_params = torch.cat((obs["base_label"], obs["privileged"]), -1)
                    ee_motion = obs["pinn_dyn"].clone()
                    prev_params = self.env.previous_params.clone()
                    smooth_valid = valid_mask & self.env.prev_valid

                    if self.freeze_policy:
                        actions = self.alg.get_policy()(obs, stochastic_output=True)
                    else:
                        actions = self.alg.act(obs)
                    if self.use_joint_pe and self.excitation is not None:
                        step_dt = float(getattr(self.env.unwrapped, "step_dt", 0.02))
                        time_s = self.env.episode_length_buf.to(self.device).float() * step_dt
                        actions = self.excitation.apply(actions, time_s)
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    if self.cfg.get("check_for_nan", True):
                        check_nan(obs, rewards, dones)
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    self.stage_ready |= dones.reshape(-1) > 0
                    if self.use_joint_pe and self.excitation is not None:
                        done_ids = torch.nonzero(dones.reshape(-1) > 0, as_tuple=False).squeeze(-1)
                        self.excitation.reset(done_ids)
                    if not self.freeze_policy:
                        self.alg.process_env_step(obs, rewards, dones, extras)
                    intrinsic_rewards = (
                        None
                        if self.freeze_policy or not self.cfg["algorithm"]["rnd_cfg"]
                        else self.alg.intrinsic_rewards
                    )
                    self.logger.process_env_step(rewards, dones, extras, intrinsic_rewards)
                    ee_error = self._mean_ee_position_error()
                    if ee_error is not None:
                        ee_errors.append(ee_error)
                    timeout_rate = self._timeout_rate(extras, dones)
                    if timeout_rate is not None:
                        timeout_rates.append(timeout_rate)
                    if bool((dones.reshape(-1) > 0).any()):
                        logged_ee = self._logged_metric(extras, "Metrics/ee_pose/position_error")
                        if logged_ee is not None:
                            logged_ee_errors.append(logged_ee)
                        logged_timeout = self._logged_metric(extras, "Episode_Termination/time_out")
                        if logged_timeout is not None:
                            logged_timeout_rates.append(logged_timeout)

                    self.pinn_trainer.buffer.add(
                        history=history,
                        true_params=true_params,
                        ee_motion=ee_motion,
                        valid_mask=valid_mask & self.train_mask,
                        prev_params=prev_params,
                        smooth_valid=smooth_valid & self.train_mask,
                    )
                    self.pinn_trainer.val_buffer.add(
                        history=history,
                        true_params=true_params,
                        ee_motion=ee_motion,
                        valid_mask=valid_mask & self.val_mask,
                        prev_params=prev_params,
                        smooth_valid=smooth_valid & self.val_mask,
                    )
                    if self.identifiability is not None:
                        features = collect_identification_features(self.env.unwrapped)
                        self.identifiability.update(
                            features["ee_motion"],
                            dual_motion=obs["pinn_dyn"],
                            dones=dones,
                            jacobian=features["jacobian"],
                            rotation=features["rotation"],
                            arm_vel=features["arm_vel"],
                            arm_column_ids=features["arm_column_ids"],
                        )

                stop = time.time()
                collect_time = stop - start
                start = stop
                if not self.freeze_policy:
                    self.alg.compute_returns(obs)

            if self.freeze_policy:
                loss_dict = {"value": 0.0, "surrogate": 0.0, "entropy": 0.0}
            else:
                loss_dict = self.alg.update()
            pinn_start = time.time()
            pinn_metrics = self.pinn_trainer.update()
            if self.probe_start < self.env.num_envs and pinn_metrics:
                sl = slice(self.probe_start, None)
                probe = shape_probe_metrics(
                    self.env.last_params[sl], torch.cat((obs["base_label"][sl], obs["privileged"][sl]), -1),
                    (self.history.valid_mask() & self.stage_ready)[sl],
                )
                pinn_metrics.update({"val_" + k: v for k, v in probe.items()})
            pinn_time = time.time() - pinn_start
            self.pinn.eval()

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it

            self.logger.log(
                it=it,
                start_it=start_it,
                total_it=total_it,
                collect_time=collect_time,
                learn_time=learn_time,
                loss_dict=loss_dict,
                learning_rate=self.alg.learning_rate,
                action_std=self.alg.get_policy().output_std,
                rnd_weight=self.alg.rnd.weight if self.cfg["algorithm"]["rnd_cfg"] else None,
            )
            self._log_pinn_metrics(it, pinn_metrics, pinn_time)
            self._log_identifiability(it)
            self._update_curriculum(
                it,
                logged_timeout_rates or timeout_rates,
                logged_ee_errors or ee_errors,
            )

            if self.logger.writer is not None and it % self.cfg["save_interval"] == 0:
                self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))  # type: ignore

        if self.logger.writer is not None:
            self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))  # type: ignore
            self.logger.stop_logging_writer()

    def _update_curriculum(self, iteration: int, timeout_rates: list[float], ee_errors: list[float]) -> None:
        if self.curriculum is None:
            return
        timeout = sum(timeout_rates) / len(timeout_rates) if timeout_rates else None
        ee_pos = sum(ee_errors) / len(ee_errors) if ee_errors else None
        changed = self.curriculum.observe(iteration, timeout, ee_pos)
        stage = self.curriculum.stage
        print(
            "[CURRICULUM] "
            f"stage={stage.name} in_stage={self.curriculum.iterations_in_stage(iteration)}/"
            f"{stage.max_iterations} window={self.curriculum.stable_count}/"
            f"{self.curriculum.stable_iterations} "
            f"timeout={self.curriculum.last_timeout:.4f} ee_pos={self.curriculum.last_ee_pos:.4f} "
            f"freeze_policy={int(stage.freeze_policy)}"
        )
        if self.logger.writer is not None:
            self.logger.writer.add_scalar("Curriculum/stage_index", float(self.curriculum.stage_index), iteration)
            self.logger.writer.add_scalar("Curriculum/stable_count", float(self.curriculum.stable_count), iteration)
            self.logger.writer.add_scalar("Curriculum/freeze_policy", float(stage.freeze_policy), iteration)
        if changed:
            self._apply_curriculum_stage(stage)
            if self.excitation is not None:
                self.excitation.reset(torch.arange(self.excitation.num_envs, device=self.device))
            self.save(os.path.join(self.logger.log_dir, f"model_{iteration}.pt"))  # type: ignore

    def _log_pinn_metrics(self, iteration: int, metrics: dict[str, float], pinn_time: float) -> None:
        if not metrics:
            status = "waiting for valid history samples" if self.pinn_trainer.active else "policy only"
            print(f"[PINN] iteration {iteration}: {status}")
            return
        print(f"[PINN] loss={metrics['total_loss']:.5f}")
        for name in self.pinn_trainer.active:
            prefix = "val_" + name + "/"
            if prefix + "mass_mae_kg" in metrics:
                print(f"[{name}] val mass={metrics[prefix+'mass_mae_kg']:.4f} kg "
                      f"COM={metrics[prefix+'com_error_mm']:.1f} mm "
                      f"shape R2={metrics.get(prefix+'inertia_shape_r2', float('nan')):.3f}")
        if self.logger.writer is None:
            return
        for key, value in metrics.items():
            if "/" in key or key.endswith("whole_body_loss"):
                tag = "Validation/" + key[4:] if key.startswith("val_") else "PINN/" + key
                self.logger.writer.add_scalar(tag, value, iteration)
        mapping = {
            "total_loss": "PINN/total_loss",
            "mass_loss": "PINN/mass_loss",
            "com_loss": "PINN/com_loss",
            "inertia_loss": "PINN/inertia_loss",
            "force_loss": "PINN/force_loss",
            "torque_loss": "PINN/torque_loss",
            "smooth_loss": "PINN/smooth_loss",
            "mass_mae_kg": "PINN/mass_mae",
            "mass_rmse_kg": "PINN/mass_rmse",
            "com_error_mm": "Identification/com_error_mm",
            "com_norm_error_mm": "PINN/com_norm_error",
            "com_x_mae_mm": "PINN/com_x_mae",
            "com_y_mae_mm": "PINN/com_y_mae",
            "com_z_mae_mm": "PINN/com_z_mae",
            "com_zero_baseline_mm": "PINN/com_zero_baseline_mm",
            "predicted_mass_mean": "PINN/predicted_mass_mean",
            "predicted_mass_std": "PINN/predicted_mass_std",
            "true_mass_mean": "PINN/true_mass_mean",
            "true_mass_std": "PINN/true_mass_std",
            "mass_mean_baseline_kg": "PINN/mass_mean_baseline_kg",
            "predicted_com_std_mm": "PINN/predicted_com_std_mm",
            "inertia_relative_error": "PINN/inertia_relative_error",
            "force_rmse_N": "PINN/force_rmse",
            "torque_rmse_Nm": "PINN/torque_rmse",
            "min_inertia_eigenvalue": "PINN/min_inertia_eigenvalue",
            "min_pseudo_inertia_eigenvalue": "PINN/min_pseudo_inertia_eigenvalue",
            "triangle_inequality_violation": "PINN/triangle_inequality_violation",
            "invalid_parameter_ratio": "Physics/invalid_parameter_ratio",
            "grad_norm": "PINN/gradient_norm",
            "learning_rate": "JointTraining/pinn_learning_rate",
            "val_mass_mae_kg": "Validation/mass_mae_kg",
            "val_mass_rmse_kg": "Validation/mass_rmse_kg",
            "val_com_error_mm": "Validation/com_error_mm",
            "val_com_x_mae_mm": "Validation/com_x_mae_mm",
            "val_com_y_mae_mm": "Validation/com_y_mae_mm",
            "val_com_z_mae_mm": "Validation/com_z_mae_mm",
            "val_inertia_relative_error": "Validation/inertia_relative_error",
            "val_force_rmse_N": "Validation/force_rmse_N",
            "val_torque_rmse_Nm": "Validation/torque_rmse_Nm",
            "val_predicted_mass_std": "Validation/predicted_mass_std",
            "val_com_zero_baseline_mm": "Validation/com_zero_baseline_mm",
        }
        for key, tag in mapping.items():
            if key in metrics:
                self.logger.writer.add_scalar(tag, metrics[key], iteration)
        self.logger.writer.add_scalar("PINN/beta", self.env.beta, iteration)
        self.logger.writer.add_scalar("JointTraining/beta", self.env.beta, iteration)
        self.logger.writer.add_scalar("JointTraining/pinn_update_time", pinn_time, iteration)

    def _log_identifiability(self, iteration: int) -> None:
        if self.identifiability is None:
            return
        metrics = self.identifiability.metrics()
        if not metrics:
            return
        print(
            "[ID] "
            f"win_rank={metrics.get('window_rank', 0.0):.2f} "
            f"win_logdet={metrics.get('window_logdet', 0.0):.2f} "
            f"win_lmin={metrics.get('window_lambda_min', 0.0):.3e} "
            f"win_I={metrics.get('window_inertia_lambda_min', 0.0):.3e} "
            f"dual_rank={metrics.get('combined_rank', 0.):.2f} "
            f"base_lmin={metrics.get('base_lambda_min', float('nan')):.3e} "
            f"arm_lmin={metrics.get('arm_lambda_min', float('nan')):.3e} "
            f"fric_lmin={metrics.get('friction_lambda_min', float('nan')):.3e}"
        )
        if self.logger.writer is None:
            return
        for key, value in metrics.items():
            self.logger.writer.add_scalar(f"Identifiability/{key}", value, iteration)

    def save(self, path: str, infos: dict | None = None) -> None:
        saved_dict = self.alg.save()
        saved_dict["iter"] = self.current_learning_iteration
        saved_dict["infos"] = infos
        saved_dict["payload_order"] = ("base", "ee")
        saved_dict["pinn_cfg"] = self.pinn_cfg
        saved_dict["pinn_state_dict"] = self.pinn.state_dict()
        saved_dict["pinn_optimizer_state_dict"] = self.pinn_trainer.optimizer.state_dict()
        if self.curriculum is not None:
            saved_dict["curriculum_state_dict"] = self.curriculum.state_dict()
        torch.save(saved_dict, path)
        self.logger.save_model(path, self.current_learning_iteration)

    def load(
        self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None
    ) -> dict:
        loaded_dict = torch.load(path, weights_only=False, map_location=map_location)
        load_iteration = self.alg.load(loaded_dict, load_cfg, strict)
        state = loaded_dict.get("pinn_state_dict", {})
        if "encoder.encoder.weight_ih_l0" in state:
            self.pinn.warm_start_ee(state)
            print("[PINN] Migrated EE weights. Starting a fresh dual-load curriculum and PINN optimizer.")
            return loaded_dict.get("infos")
        if "pinn_state_dict" in loaded_dict:
            self.pinn.load_state_dict(loaded_dict["pinn_state_dict"], strict=strict)
        if "pinn_optimizer_state_dict" in loaded_dict:
            self.pinn_trainer.optimizer.load_state_dict(loaded_dict["pinn_optimizer_state_dict"])
        if load_iteration:
            self.current_learning_iteration = loaded_dict["iter"] + 1
        if self.curriculum is not None:
            if "curriculum_state_dict" in loaded_dict:
                self.curriculum.load_state_dict(loaded_dict["curriculum_state_dict"])
            else:
                self.curriculum.infer_from_iteration(self.current_learning_iteration - 1)
            self._apply_curriculum_stage(self.curriculum.stage)
        return loaded_dict["infos"]
