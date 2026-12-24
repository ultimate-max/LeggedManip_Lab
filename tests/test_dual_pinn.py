"""CPU tests for the dual-load training path, independent of Isaac Sim."""
from copy import deepcopy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load_pinn import load_pinn_package

load_pinn_package()

from LeggedManip_Lab.pinn.algorithms.pinn_trainer import PinnTrainer
from LeggedManip_Lab.pinn.config.pinn_cfg import PINN_CFG
from LeggedManip_Lab.pinn.excitation.excitation_curriculum import ExcitationCurriculum
from LeggedManip_Lab.pinn.excitation.information_matrix import (
    DEFAULT_PARAM_SCALE, dual_information_metrics, schur_payload_information,
)
from LeggedManip_Lab.pinn.excitation.whole_body_regressor import dual_regressor
from LeggedManip_Lab.pinn.models.dual_pinn import DualPinn
from LeggedManip_Lab.pinn.models.hard_pinn import HardPinn
from LeggedManip_Lab.pinn.physics.newton_euler import payload_wrench
from LeggedManip_Lab.pinn.physics.payload_dynamics import (
    sample_base_payload, sample_payload_inertial_parameters,
)
from LeggedManip_Lab.pinn.utils.metrics import inertia_metrics, physics_metrics


def samples(n):
    base = sample_base_payload(n, "cpu", PINN_CFG["domain_randomization"]["base_payload"], 10)
    ee = sample_payload_inertial_parameters(n)
    motion = torch.randn(n, 72)
    angle = torch.tensor(0.7)
    c, s = angle.cos(), angle.sin()
    motion[:, 24:33] = torch.tensor([c, -s, 0., s, c, 0., 0., 0., 1.])
    return base, ee, motion


def test_dual_generalized_load_matches_newton_euler():
    base, ee, motion = samples(40)
    params = torch.cat([base["params"], ee["params"]], -1)
    actual = (dual_regressor(motion) @ params[..., None]).squeeze(-1)
    def wrench(sample, m):
        return payload_wrench(sample["mass"], sample["com"], sample["inertia_com"], *m.split(3, -1))

    wb = wrench(base, motion[:, :12])
    we = wrench(ee, motion[:, 12:24])
    rot = motion[:, 24:33].reshape(-1, 3, 3)
    f = (rot @ we[:, :3, None]).squeeze(-1)
    moment = (rot @ we[:, 3:, None]).squeeze(-1) + torch.linalg.cross(motion[:, 33:36], f)
    arm = (motion[:, 36:].reshape(-1, 6, 6).mT @ we[..., None]).squeeze(-1)
    expected = torch.cat((wb + torch.cat((f, moment), -1), arm), -1)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    metrics = dual_information_metrics(motion.reshape(2, 20, 72))
    assert metrics["combined_rank"] == 20
    assert metrics["base_given_ee_lambda_min"] > 0
    assert metrics["ee_given_base_lambda_min"] > 0


def test_schur_scaled_positive_and_matches_reference():
    y = torch.randn(16, 20, 6, 10, dtype=torch.double)
    z = torch.randn(16, 20, 6, 12, dtype=torch.double)
    result = schur_payload_information(y, z)
    x = y.flatten(1, 2) * y.new_tensor(DEFAULT_PARAM_SCALE)
    z = z.flatten(1, 2)
    cross = x.mT @ z
    ref = x.mT @ x + 1e-6 * torch.eye(10) - cross @ torch.linalg.solve(z.mT @ z + 1e-6 * torch.eye(12), cross.mT)
    torch.testing.assert_close(result, ref)
    assert torch.isfinite(torch.logdet(result)).all()
    assert torch.linalg.eigvalsh(result).min() > 0


def test_legacy_weight_migration():
    old, new = HardPinn(), DualPinn(PINN_CFG)
    torch.nn.init.normal_(old.decoder.decoder[-1].weight, std=0.02)
    new.warm_start_ee(old.state_dict())
    h = torch.randn(4, 50, 88)
    torch.testing.assert_close(new.ee.predict_params(h), old.predict_params(h[..., :73]))


def test_dual_training_and_isolation():
    cfg = deepcopy(PINN_CFG)
    cfg["history"].update(length=12, ee_length=8)
    cfg["training"].update(batch_size=32, updates_per_iteration=2, replay_capacity=128)
    model = DualPinn(cfg)
    trainer = PinnTrainer(model, cfg, "cpu")
    base, ee, motion = samples(64)
    params = torch.cat([base["params"], ee["params"]], -1)
    for active in (("ee",), ("base",), ("base", "ee")):
        trainer.set_active(active)
        for buffer in (trainer.buffer, trainer.val_buffer):
            buffer.add(torch.randn(64, 12, 88), params, motion, torch.ones(64, dtype=torch.bool))
        results = trainer.update()
        assert torch.isfinite(torch.tensor(list(results.values()))).all()
        for name in ("base", "ee"):
            assert (f"val_{name}/mass_mae_kg" in results) == (name in active)
            assert (getattr(model, name).decoder.decoder[-1].shape.weight.grad is not None) == (name in active)
    assert "val_whole_body_loss" in results
    assert model.predict_params(torch.randn(8, 12, 88)).shape == (8, 20)


def test_payload_stages_and_empty():
    stages = ExcitationCurriculum(PINN_CFG["curriculum"]).stages
    assert [s.base_cap for s in stages] == [0, 0, 5, 10, 10, 20, 20]
    assert stages[-1].freeze_policy
    cfg = PINN_CFG["domain_randomization"]["base_payload"]
    assert sample_base_payload(20, "cpu", cfg, 0)["params"].count_nonzero() == 0
    base = sample_base_payload(512, "cpu", cfg, 5)
    assert base["mass"].max() <= 5
    assert physics_metrics(base["params"])["invalid_parameter_ratio"] == 0
    metrics = inertia_metrics(base["params"], base["params"], 0.012)
    assert metrics["inertia_shape_r2"] == 1


def test_shape_probes_match_mass_and_com_and_measure_collapse():
    from LeggedManip_Lab.pinn.physics.payload_dynamics import shape_probe
    from LeggedManip_Lab.pinn.utils.metrics import shape_probe_metrics

    base, ee, _ = samples(12)
    for payload, is_base in [(base, True), (ee, False)]:
        original = payload["params"].clone()
        shape_probe(payload, torch.arange(12), 4, is_base, 1.)
        assert torch.equal(payload["params"][:4], original[:4])
        assert payload["params"][4:, :4].std(0).max() == 0
    truth = torch.cat((base["params"], ee["params"]), -1)[4:]
    valid = torch.ones(8, dtype=torch.bool)
    assert set(shape_probe_metrics(truth, truth, valid).values()) == {0.}
    assert set(shape_probe_metrics(truth[:1].expand_as(truth), truth, valid).values()) == {1.}


def test_partial_reset_restores_nominal_without_accumulation(monkeypatch):
    """Exercise the real reset event with an in-memory PhysX view."""
    import importlib.util
    from types import ModuleType, SimpleNamespace
    from _load_pinn import PKG_ROOT

    for name in ("isaaclab", "isaaclab.assets", "isaaclab.managers"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["isaaclab.assets"].Articulation = object
    sys.modules["isaaclab.managers"].ManagerTermBase = object
    sys.modules["isaaclab.managers"].SceneEntityCfg = object
    path = PKG_ROOT / "tasks/manager_based/leggedmanip_lab/mdp/payload_events.py"
    spec = importlib.util.spec_from_file_location("reset_event", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    mass = torch.tensor([[30., 0.4]]).repeat(8, 1)
    com = torch.zeros(8, 2, 7)
    com[..., 6] = 1
    inertia = torch.eye(3).reshape(1, 1, 9).repeat(8, 2, 1)
    view = SimpleNamespace()
    for key, tensor in (("masses", mass), ("coms", com), ("inertias", inertia)):
        setattr(view, "get_" + key, lambda t=tensor: t)
        setattr(view, "set_" + key, lambda value, ids, t=tensor: t.index_copy_(0, ids.long(), value[ids.long()]))
    robot = SimpleNamespace(root_physx_view=view, num_bodies=2,
                            find_bodies=lambda name: ([0 if name == "base" else 1], []))
    env = SimpleNamespace(device="cpu", scene={"robot": robot}, num_envs=8, shape_probe_start=4)
    cfg = SimpleNamespace(name="robot")
    reset = module.randomize_end_effector_payload.__call__
    reset(None, env, None, cfg)
    saved = [v.clone() for v in (mass, com, inertia)]
    for _ in range(3):
        reset(None, env, torch.arange(4, 8), cfg)
    for old, current in zip(saved, (mass, com, inertia)):
        torch.testing.assert_close(old, current)
    env.payload_stage = (0., False)
    reset(None, env, torch.arange(4, 8), cfg)
    torch.testing.assert_close(mass[4:], torch.tensor([[30., 0.4]]).repeat(4, 1))
    assert env.base_payload_params[4:].count_nonzero() == 0
    assert env.payload_params[4:].count_nonzero() == 0
