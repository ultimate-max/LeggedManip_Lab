"""Automatic loco-manipulation, excitation tracking, and frozen-policy identification."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExcitationStage:
    name: str
    update_policy: bool
    update_pinn: bool
    command: str
    freeze_policy: bool
    joint_pe: bool
    min_iterations: int
    max_iterations: int
    base_cap: float | None = None
    enable_ee: bool = True


DEFAULT_STAGES = (
    ExcitationStage("loco_manipulation", True, True, "random", False, True, 3000, 8000),
    ExcitationStage("excitation_tracking", True, True, "mixed", False, True, 1500, 5000),
    ExcitationStage("identification", False, True, "mixed", True, True, 5000, 5000),
)


def stages_from_cfg(cfg: dict | None = None) -> tuple[ExcitationStage, ...]:
    cfg = cfg or {}
    loco = cfg.get("loco", {})
    excitation = cfg.get("excitation", {})
    identification = cfg.get("identification", {})
    ident_iters = int(identification.get("iterations", identification.get("max_iterations", 5000)))
    if cfg.get("payload_stages"):
        stages = []
        for name, minimum, maximum, cap, ee in cfg["payload_stages"]:
            opts = loco if name in ("nominal", "ee_only") else excitation
            stages.append(ExcitationStage(
                name, True, name != "nominal", opts.get("command", "mixed"), False,
                name != "nominal" and opts.get("joint_pe", True), minimum, maximum, cap, ee,
            ))
        return (*stages, ExcitationStage(
            "identification", False, True, identification.get("command", "mixed"), True,
            identification.get("joint_pe", True), ident_iters, ident_iters, stages[-1].base_cap, True,
        ))
    return (
        ExcitationStage(
            "loco_manipulation",
            True,
            True,
            str(loco.get("command", "random")),
            False,
            bool(loco.get("joint_pe", True)),
            int(loco.get("min_iterations", 3000)),
            int(loco.get("max_iterations", 8000)),
        ),
        ExcitationStage(
            "excitation_tracking",
            True,
            True,
            str(excitation.get("command", "mixed")),
            False,
            bool(excitation.get("joint_pe", True)),
            int(excitation.get("min_iterations", 1500)),
            int(excitation.get("max_iterations", 5000)),
        ),
        ExcitationStage(
            "identification",
            False,
            True,
            str(identification.get("command", "mixed")),
            True,
            bool(identification.get("joint_pe", True)),
            ident_iters,
            ident_iters,
        ),
    )


def curriculum_total_iterations(cfg: dict | None = None) -> int:
    return int(sum(stage.max_iterations for stage in stages_from_cfg(cfg)))


class ExcitationCurriculum:
    """Advance stages from tracking stability, then freeze the policy for identification."""

    def __init__(self, cfg: dict | None = None, stages: tuple[ExcitationStage, ...] | None = None) -> None:
        self.cfg = cfg or {}
        self.stages = stages or stages_from_cfg(self.cfg)
        self.stage_index = 0
        self.stage_start_iteration = 0
        self.stable_count = 0
        self.finished = False
        self.last_timeout = 0.0
        self.last_ee_pos = 1.0e9
        self.stable_iterations = int(self.cfg.get("stable_iterations", 300))
        self.timeout_min = float(self.cfg.get("timeout_min", 0.99))
        self.ee_pos_max = float(self.cfg.get("ee_pos_max", 0.10))
        self._timeout_window: list[float] = []
        self._ee_window: list[float] = []

    @property
    def stage(self) -> ExcitationStage:
        return self.stages[self.stage_index]

    def iterations_in_stage(self, iteration: int) -> int:
        return max(0, int(iteration) - int(self.stage_start_iteration) + 1)

    def tracking_ready(self, timeout: float | None, ee_pos: float | None) -> bool:
        if timeout is None or ee_pos is None:
            return False
        return float(timeout) >= self.timeout_min and float(ee_pos) <= self.ee_pos_max

    def tracking_window_ready(self) -> bool:
        if len(self._timeout_window) < self.stable_iterations or len(self._ee_window) < self.stable_iterations:
            return False
        return self.tracking_ready(self.last_timeout, self.last_ee_pos)

    def _reset_stability_window(self) -> None:
        self.stable_count = 0
        self._timeout_window.clear()
        self._ee_window.clear()

    def _update_stability_window(self, timeout: float | None, ee_pos: float | None) -> None:
        if timeout is not None:
            self._timeout_window.append(float(timeout))
            self._timeout_window = self._timeout_window[-self.stable_iterations :]
            self.last_timeout = sum(self._timeout_window) / len(self._timeout_window)
        if ee_pos is not None:
            self._ee_window.append(float(ee_pos))
            self._ee_window = self._ee_window[-self.stable_iterations :]
            self.last_ee_pos = sum(self._ee_window) / len(self._ee_window)
        self.stable_count = min(len(self._timeout_window), len(self._ee_window))

    def observe(self, iteration: int, timeout: float | None, ee_pos: float | None) -> bool:
        """Update the tracking window. Return True if the stage changed."""
        self._update_stability_window(timeout, ee_pos)
        if self.finished:
            return False

        in_stage = self.iterations_in_stage(iteration)
        stage = self.stage
        last_stage = self.stage_index >= len(self.stages) - 1
        if last_stage:
            if in_stage >= stage.max_iterations:
                self.finished = True
            return False

        ready = in_stage >= stage.min_iterations and self.tracking_window_ready()
        timed_out = in_stage >= stage.max_iterations
        if ready or timed_out:
            self.stage_index += 1
            self.stage_start_iteration = int(iteration) + 1
            self._reset_stability_window()
            return True
        return False

    def infer_from_iteration(self, iteration: int) -> None:
        """Place a resumed run onto the matching stage when no saved state exists."""
        remaining = max(0, int(iteration) + 1)
        self.stage_index = 0
        self.stage_start_iteration = 0
        self._reset_stability_window()
        self.finished = False
        for index, stage in enumerate(self.stages):
            if remaining <= stage.max_iterations or index == len(self.stages) - 1:
                self.stage_index = index
                self.stage_start_iteration = int(iteration) + 1 - remaining
                if index == len(self.stages) - 1 and remaining >= stage.max_iterations:
                    self.finished = True
                return
            remaining -= stage.max_iterations

    def state_dict(self) -> dict:
        return {
            "stage_index": self.stage_index,
            "stage_name": self.stage.name,
            "timeout_window": list(self._timeout_window),
            "ee_window": list(self._ee_window),
            "stage_start_iteration": self.stage_start_iteration,
            "stable_count": self.stable_count,
            "finished": self.finished,
            "last_timeout": self.last_timeout,
            "last_ee_pos": self.last_ee_pos,
        }

    def load_state_dict(self, state: dict) -> None:
        self.stage_index = int(state.get("stage_index", 0))
        if state.get("stage_name", self.stage.name) != self.stage.name:
            raise ValueError("Checkpoint curriculum does not match the configured payload stages")
        self.stage_start_iteration = int(state.get("stage_start_iteration", 0))
        self.stable_count = int(state.get("stable_count", 0))
        self.finished = bool(state.get("finished", False))
        self.last_timeout = float(state.get("last_timeout", 0.0))
        self.last_ee_pos = float(state.get("last_ee_pos", 1.0e9))
        self._timeout_window = list(state.get("timeout_window", []))[-self.stable_iterations:]
        self._ee_window = list(state.get("ee_window", []))[-self.stable_iterations:]

    def stage_at(self, tracking_ready: bool, identification_ready: bool = False) -> ExcitationStage:
        if not tracking_ready:
            return self.stages[0]
        if not identification_ready:
            return self.stages[1]
        return self.stages[-1]
