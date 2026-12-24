"""Independent optimizer loop for the hard-constrained PINN."""

from __future__ import annotations

import torch

from LeggedManip_Lab.pinn.algorithms.pinn_losses import dual_loss
from LeggedManip_Lab.pinn.models.dual_pinn import DualPinn
from LeggedManip_Lab.pinn.storage.dynamics_replay_buffer import DynamicsReplayBuffer
from LeggedManip_Lab.pinn.utils.metrics import identification_metrics, inertia_metrics, physics_metrics, wrench_metrics


class PinnTrainer:
    """Train the PINN with a dedicated optimizer and replay buffer."""

    def __init__(self, model: DualPinn, cfg: dict, device: torch.device | str) -> None:
        self.model = model
        self.cfg = cfg
        self.device = torch.device(device)
        opt_cfg = cfg["optimizer"]
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=opt_cfg["learning_rate"],
            weight_decay=opt_cfg["weight_decay"],
        )
        self.max_grad_norm = opt_cfg["max_grad_norm"]
        train_cfg = cfg["training"]
        self.buffer = DynamicsReplayBuffer(
            capacity=train_cfg["replay_capacity"],
            history_length=cfg["history"]["length"],
            obs_dim=cfg["history"]["observation_dim"],
            device=self.device, param_dim=20, motion_dim=72,
        )
        val_capacity = max(4096, train_cfg["replay_capacity"] // 5)
        self.val_buffer = DynamicsReplayBuffer(
            capacity=val_capacity,
            history_length=cfg["history"]["length"],
            obs_dim=cfg["history"]["observation_dim"],
            device=self.device, param_dim=20, motion_dim=72,
        )
        self.batch_size = train_cfg["batch_size"]
        self.updates_per_iteration = train_cfg["updates_per_iteration"]
        self.active = ("base", "ee")

    def set_active(self, active):
        self.active = active
        for buf in (self.buffer, self.val_buffer):
            buf.ptr = buf.size = 0

    def update(self):
        if not self.active or len(self.buffer) < max(32, self.batch_size // 8):
            return {}
        self.model.train()
        totals = {}
        for _ in range(self.updates_per_iteration):
            batch = self.buffer.sample(min(self.batch_size, len(self.buffer)))
            pred = self.model(batch["history"])
            loss, stats = dual_loss(pred, batch, self.cfg, self.active)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            for key, value in (("total_loss", loss.detach()), ("grad_norm", norm)):
                totals[key] = totals.get(key, 0.) + value
        metrics = {k: float(v / self.updates_per_iteration) for k, v in totals.items()}
        metrics.update(self.summarize(pred, batch, stats))
        self.model.eval()
        if len(self.val_buffer) >= 32:
            with torch.no_grad():
                batch = self.val_buffer.sample(min(self.batch_size, len(self.val_buffer)))
                pred = self.model(batch["history"])
                _, stats = dual_loss(pred, batch, self.cfg, self.active)
                metrics.update({"val_" + k: v for k, v in self.summarize(pred, batch, stats).items()})
        metrics["learning_rate"] = self.optimizer.param_groups[0]["lr"]
        return metrics

    @torch.no_grad()
    def summarize(self, pred, batch, stats):
        result = {}
        if "whole_body_loss" in stats:
            result["whole_body_loss"] = float(stats["whole_body_loss"])
        for idx, name in enumerate(("base", "ee")):
            if name not in self.active:
                continue
            est = pred[name]["params"]
            truth = batch["true_params"][:, idx*10:idx*10+10]
            cfg = self.cfg["base_physics" if idx == 0 else "physics"]
            threshold = self.cfg["physics"]["empty_mass_threshold"]
            values = stats[name]
            metrics = identification_metrics(est, truth, threshold)
            metrics.update(inertia_metrics(est, truth, cfg["unit_scale"], threshold))
            metrics.update(physics_metrics(est))
            metrics.update(wrench_metrics(values["pred_wrench"], values["true_wrench"]))
            metrics.update({k: float(v) for k, v in values.items() if v.ndim == 0})
            result.update({name + "/" + k: v for k, v in metrics.items()})
            if name == "ee":
                result.update({k: v for k, v in metrics.items() if k != "total_loss"})
        return result
