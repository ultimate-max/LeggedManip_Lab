"""Two-rate identification. Output order is [base origin 10, EE origin 10]."""
import math

import torch
from torch import nn

from .hard_pinn import HardPinn


class DualPinn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        history = cfg["history"]
        self.ee_length = history["ee_length"]
        self.stride = history["base_stride"]
        if not 1 <= self.ee_length <= history["length"] or self.stride < 1:
            raise ValueError("Invalid dual PINN history configuration")
        self.ee_mass_scale = cfg["physics"]["payload_mass_max"]

        def branch(physics, extra):
            net = HardPinn(
                obs_dim=history["observation_dim"] + extra,
                hidden_dim=cfg["encoder"]["hidden_dim"],
                num_layers=cfg["encoder"]["num_layers"],
                latent_dim=cfg["encoder"]["latent_dim"],
                decoder_hidden_dims=tuple(cfg["decoder"]["hidden_dims"]),
                mass_max=physics["payload_mass_max"],
                com_max=tuple(physics["payload_com_max"]),
                inertia_eps=cfg["physics"]["inertia_eps"],
            )
            # Split the decoder without changing the legacy EE representation.
            layers = net.decoder.decoder
            last = layers[-1]
            layers[-1] = PayloadHeads(last.in_features, physics["unit_scale"])
            return net

        self.ee = branch(cfg["physics"], 0)
        self.base = branch(cfg["base_physics"], 10)

    def forward(self, history):
        ee = self.ee(history[:, -self.ee_length:])
        # The latest EE estimate is context, never a privileged label.
        slow = history[:, (history.shape[1] - 1) % self.stride::self.stride]
        context = ee["params"].detach() / self.ee_mass_scale
        base = self.base(torch.cat((slow, context[:, None].expand(-1, slow.shape[1], -1)), -1))
        return {"base": base, "ee": ee, "params": torch.cat((base["params"], ee["params"]), -1)}

    def predict_params(self, history):
        return self(history)["params"]

    def warm_start_ee(self, state):
        """Preserve the 73 original channels, initially ignore new features."""
        state = dict(state)
        key = "encoder.encoder.weight_ih_l0"
        old = state[key]
        padded = torch.zeros_like(self.ee.encoder.encoder.weight_ih_l0)
        padded[:, :old.shape[1]] = old
        state[key] = padded
        for suffix in ("weight", "bias"):
            key = "decoder.decoder.4."
            value = state.pop(key + suffix)
            state[key + "mass_com." + suffix] = value[:4]
            state[key + "shape." + suffix] = value[4:]
        self.ee.load_state_dict(state)


class PayloadHeads(nn.Module):
    def __init__(self, width, unit_scale):
        super().__init__()
        self.mass_com = nn.Linear(width, 4)
        self.shape = nn.Linear(width, 6)
        for parameter in self.parameters():
            nn.init.zeros_(parameter)
        with torch.no_grad():
            self.shape.bias[[0, 2, 5]] = math.log(math.expm1(math.sqrt(unit_scale / 2)))

    def forward(self, x):
        return torch.cat((self.mass_com(x), self.shape(x)), -1)
