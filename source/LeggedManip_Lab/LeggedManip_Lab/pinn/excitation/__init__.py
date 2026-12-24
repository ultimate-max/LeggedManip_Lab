"""Excitation trajectory design and payload information metrics."""

from .excitation_curriculum import (
    DEFAULT_STAGES,
    ExcitationCurriculum,
    ExcitationStage,
    curriculum_total_iterations,
    stages_from_cfg,
)
from .factory import make_generator, make_mixed_generator
from .fourier_generator import FourierPoseGenerator, JointFourierGenerator, enforce_fourier_boundary
from .identifiability import IdentifiabilityMonitor
from .information_matrix import fisher_information, information_metrics, sliding_window_metrics, stacked_regressor
from .payload_regressor import payload_regressor, wrench_from_regressor
from .trajectory_optimizer import FourierCemOptimizer
from .whole_body_regressor import whole_body_payload_regressor

__all__ = [
    "DEFAULT_STAGES",
    "ExcitationCurriculum",
    "ExcitationStage",
    "curriculum_total_iterations",
    "stages_from_cfg",
    "FourierCemOptimizer",
    "FourierPoseGenerator",
    "IdentifiabilityMonitor",
    "JointFourierGenerator",
    "enforce_fourier_boundary",
    "fisher_information",
    "information_metrics",
    "make_generator",
    "make_mixed_generator",
    "payload_regressor",
    "sliding_window_metrics",
    "stacked_regressor",
    "whole_body_payload_regressor",
    "wrench_from_regressor",
]
