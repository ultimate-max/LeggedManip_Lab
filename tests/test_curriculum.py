"""Unit tests for automatic PINN training curriculum."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load_pinn import load_pinn_package  # noqa: E402

load_pinn_package()

from LeggedManip_Lab.pinn.excitation.excitation_curriculum import (  # noqa: E402
    ExcitationCurriculum,
    curriculum_total_iterations,
    stages_from_cfg,
)


def _cfg() -> dict:
    return {
        "stable_iterations": 3,
        "timeout_min": 0.99,
        "ee_pos_max": 0.10,
        "loco": {"min_iterations": 5, "max_iterations": 10, "command": "random", "joint_pe": True},
        "excitation": {"min_iterations": 4, "max_iterations": 8, "command": "mixed", "joint_pe": False},
        "identification": {"iterations": 6, "command": "mixed", "joint_pe": False},
    }


def test_curriculum_total_iterations():
    assert curriculum_total_iterations(_cfg()) == 24
    stages = stages_from_cfg(_cfg())
    assert stages[0].command == "random"
    assert stages[1].freeze_policy is False
    assert stages[2].freeze_policy is True


def test_default_loco_switches_on_tracking_budget():
    stages = stages_from_cfg()
    assert stages[0].min_iterations == 3000
    assert stages[0].max_iterations == 8000
    assert curriculum_total_iterations() == 18000
    assert stages[1].joint_pe is True
    assert stages[2].joint_pe is True
    assert stages[2].freeze_policy is True


def test_loco_does_not_advance_before_min_iterations():
    curriculum = ExcitationCurriculum(_cfg())
    for it in range(4):
        changed = curriculum.observe(it, timeout=1.0, ee_pos=0.05)
        assert changed is False
        assert curriculum.stage.name == "loco_manipulation"


def test_loco_advances_after_stable_tracking():
    curriculum = ExcitationCurriculum(_cfg())
    for it in range(7):
        curriculum.observe(it, timeout=0.995, ee_pos=0.08)
    assert curriculum.stage.name == "excitation_tracking"
    assert curriculum.stage.freeze_policy is False


def test_unstable_tracking_resets_stability():
    curriculum = ExcitationCurriculum(_cfg())
    for it in range(4):
        curriculum.observe(it, timeout=1.0, ee_pos=0.05)
    curriculum.observe(4, timeout=1.0, ee_pos=0.30)
    assert curriculum.tracking_window_ready() is False
    assert curriculum.stage.name == "loco_manipulation"


def test_rolling_window_ignores_single_noisy_iteration():
    cfg = _cfg()
    cfg["stable_iterations"] = 5
    cfg["loco"]["min_iterations"] = 6
    cfg["loco"]["max_iterations"] = 12
    curriculum = ExcitationCurriculum(cfg)
    for it in range(5):
        curriculum.observe(it, timeout=0.995, ee_pos=0.08)
    curriculum.observe(5, timeout=0.980, ee_pos=0.12)
    assert curriculum.stage.name == "excitation_tracking"


def test_stage_force_advances_at_max_iterations():
    curriculum = ExcitationCurriculum(_cfg())
    changed = False
    for it in range(10):
        changed = curriculum.observe(it, timeout=0.5, ee_pos=0.4)
    assert changed is True
    assert curriculum.stage.name == "excitation_tracking"


def test_identification_freezes_and_finishes():
    curriculum = ExcitationCurriculum(_cfg())
    for it in range(10):
        curriculum.observe(it, timeout=0.5, ee_pos=0.4)
    for it in range(10, 18):
        curriculum.observe(it, timeout=0.5, ee_pos=0.4)
    assert curriculum.stage.name == "identification"
    assert curriculum.stage.freeze_policy is True
    for it in range(18, 24):
        curriculum.observe(it, timeout=1.0, ee_pos=0.05)
    assert curriculum.finished is True


def test_resume_state_roundtrip():
    curriculum = ExcitationCurriculum(_cfg())
    for it in range(10):
        curriculum.observe(it, timeout=0.5, ee_pos=0.4)
    restored = ExcitationCurriculum(_cfg())
    restored.load_state_dict(curriculum.state_dict())
    assert restored.stage.name == "excitation_tracking"
    assert restored.stage_start_iteration == curriculum.stage_start_iteration


def test_infer_from_iteration_places_identification():
    curriculum = ExcitationCurriculum(_cfg())
    curriculum.infer_from_iteration(20)
    assert curriculum.stage.name == "identification"
