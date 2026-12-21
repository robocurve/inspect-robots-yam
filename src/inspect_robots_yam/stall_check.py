"""Pure NumPy stall and sustained-effort detection for bimanual YAM arm joints.

Both detectors operate strictly on the twelve revolute arm joints (indices
``0..5`` and ``7..12``) and exclude the two gripper slots (indices ``6`` and
``13``), because a gripper grasping an object legitimately holds position error
and raw gripper effort values without indicating a jammed arm.

This module imports only the Python standard library and NumPy so it keeps
minimal-dependency import hygiene intact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

#: Packed 14-D indices belonging to the left and right revolute arm joints.
_ARM_SLOTS = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=np.intp)

StallReason = Literal["joint_readback_frozen", "sustained_effort_limit"]


@dataclass(frozen=True)
class StallConfig:
    """Thresholds controlling frozen-readback and sustained-effort trip detection."""

    frozen_steps: int | None = 15
    encoder_noise_eps: float = 1e-4
    settle_tolerance: float = 0.05
    effort_ceiling: float | None = 12.0
    effort_steps: int = 15


@dataclass(frozen=True)
class StallVerdict:
    """Per-step stall monitor evaluation result."""

    tripped: bool
    reason: StallReason | None = None
    detail: str = ""
    worst_slot: int | None = None
    max_pos_delta: float | None = None
    max_cmd_error: float | None = None
    max_abs_effort: float | None = None


class StallMonitor:
    """Stateful consecutive-step detector for frozen joint readback and sustained torque."""

    def __init__(self, config: StallConfig | None = None) -> None:
        self._config = config if config is not None else StallConfig()
        self._prev_pos: npt.NDArray[np.float64] | None = None
        self._frozen_count: int = 0
        self._effort_count: int = 0

    @property
    def config(self) -> StallConfig:
        """Return the immutable threshold configuration for this monitor."""
        return self._config

    def reset(self, initial_pos: npt.ArrayLike | None = None) -> None:
        """Clear consecutive fault counters and optionally seed the initial arm pose."""
        self._frozen_count = 0
        self._effort_count = 0
        if initial_pos is not None:
            self._prev_pos = np.asarray(initial_pos, dtype=np.float64)[_ARM_SLOTS].copy()
        else:
            self._prev_pos = None

    def update(
        self,
        cmd: npt.ArrayLike,
        pos: npt.ArrayLike,
        effort: npt.ArrayLike | None = None,
    ) -> StallVerdict:
        """Evaluate one control step against frozen-readback and effort thresholds."""
        cmd_arm = np.asarray(cmd, dtype=np.float64)[_ARM_SLOTS]
        pos_arm = np.asarray(pos, dtype=np.float64)[_ARM_SLOTS]

        cmd_errors = np.abs(cmd_arm - pos_arm)
        max_cmd_error = float(np.max(cmd_errors))
        frozen_worst_slot = int(_ARM_SLOTS[int(np.argmax(cmd_errors))])

        max_pos_delta: float | None = None
        frozen_detail: str | None = None
        if self._config.frozen_steps is not None:
            if self._prev_pos is not None:
                delta = float(np.max(np.abs(pos_arm - self._prev_pos)))
                max_pos_delta = delta
                if (
                    delta < self._config.encoder_noise_eps
                    and max_cmd_error > self._config.settle_tolerance
                ):
                    self._frozen_count += 1
                else:
                    self._frozen_count = 0
                if self._frozen_count >= self._config.frozen_steps:
                    frozen_detail = (
                        f"joint readback frozen for {self._frozen_count} consecutive steps "
                        f"(max pos delta {delta:.6f} rad < "
                        f"{self._config.encoder_noise_eps:g} rad, "
                        f"max cmd error {max_cmd_error:.4f} rad > "
                        f"{self._config.settle_tolerance:g} rad)"
                    )
            self._prev_pos = pos_arm.copy()
        else:
            self._frozen_count = 0
            self._prev_pos = None

        max_abs_effort: float | None = None
        effort_worst_slot: int | None = None
        effort_detail: str | None = None
        if self._config.effort_ceiling is not None and effort is not None:
            effort_arm = np.abs(np.asarray(effort, dtype=np.float64)[_ARM_SLOTS])
            peak_effort = float(np.max(effort_arm))
            max_abs_effort = peak_effort
            effort_worst_slot = int(_ARM_SLOTS[int(np.argmax(effort_arm))])
            if peak_effort > self._config.effort_ceiling:
                self._effort_count += 1
            else:
                self._effort_count = 0
            if self._effort_count >= self._config.effort_steps:
                effort_detail = (
                    f"arm joint effort exceeded {self._config.effort_ceiling:g} N*m for "
                    f"{self._effort_count} consecutive steps "
                    f"(max |effort| {peak_effort:.3f} N*m)"
                )
        else:
            self._effort_count = 0

        if frozen_detail is not None:
            return StallVerdict(
                tripped=True,
                reason="joint_readback_frozen",
                detail=frozen_detail,
                worst_slot=frozen_worst_slot,
                max_pos_delta=max_pos_delta,
                max_cmd_error=max_cmd_error,
                max_abs_effort=max_abs_effort,
            )

        if effort_detail is not None:
            return StallVerdict(
                tripped=True,
                reason="sustained_effort_limit",
                detail=effort_detail,
                worst_slot=effort_worst_slot,
                max_pos_delta=max_pos_delta,
                max_cmd_error=max_cmd_error,
                max_abs_effort=max_abs_effort,
            )

        return StallVerdict(
            tripped=False,
            max_pos_delta=max_pos_delta,
            max_cmd_error=max_cmd_error,
            max_abs_effort=max_abs_effort,
        )
