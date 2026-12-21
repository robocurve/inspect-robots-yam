"""Tests for pure NumPy arm stall and sustained-effort detection."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

import inspect_robots_yam.stall_check as stall_check_module
from inspect_robots_yam.stall_check import _ARM_SLOTS, StallConfig, StallMonitor


def test_stall_check_imports_only_stdlib_and_numpy() -> None:
    path = Path(stall_check_module.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module.split(".")[0])
    assert imported <= (sys.stdlib_module_names | {"numpy"})


def test_arm_slots_exclude_both_grippers() -> None:
    assert list(_ARM_SLOTS) == [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]


def test_frozen_readback_trips_after_configured_consecutive_steps() -> None:
    monitor = StallMonitor(
        StallConfig(
            frozen_steps=3,
            encoder_noise_eps=1e-4,
            settle_tolerance=0.05,
            effort_ceiling=None,
        )
    )
    assert monitor.config.frozen_steps == 3
    cmd = np.zeros(14)
    cmd[2] = 0.5
    frozen_pos = np.zeros(14)

    # First call without reset(initial_pos) records baseline, then 3 frozen steps trip.
    assert not monitor.update(cmd, frozen_pos).tripped
    assert not monitor.update(cmd, frozen_pos).tripped
    assert not monitor.update(cmd, frozen_pos).tripped
    verdict = monitor.update(cmd, frozen_pos)

    assert verdict.tripped is True
    assert verdict.reason == "joint_readback_frozen"
    assert verdict.worst_slot == 2
    assert verdict.max_pos_delta == pytest.approx(0.0)
    assert verdict.max_cmd_error == pytest.approx(0.5)
    assert "3 consecutive steps" in verdict.detail


def test_frozen_readback_counter_resets_when_arm_moves_or_settles() -> None:
    monitor = StallMonitor(
        StallConfig(
            frozen_steps=3,
            encoder_noise_eps=1e-4,
            settle_tolerance=0.05,
            effort_ceiling=None,
        )
    )
    cmd = np.zeros(14)
    cmd[1] = 0.5
    pos = np.zeros(14)
    monitor.reset(pos)

    assert not monitor.update(cmd, pos).tripped
    assert not monitor.update(cmd, pos).tripped
    # Arm advances on step 3 -> frozen counter resets to 0.
    pos_moved = pos.copy()
    pos_moved[1] = 0.02
    assert not monitor.update(cmd, pos_moved).tripped
    # Needs another 3 consecutive frozen steps to trip.
    assert not monitor.update(cmd, pos_moved).tripped
    assert not monitor.update(cmd, pos_moved).tripped
    assert monitor.update(cmd, pos_moved).tripped

    # When already within settle_tolerance, holding stationary never trips.
    monitor.reset(pos)
    near_cmd = np.zeros(14)
    near_cmd[1] = 0.02
    for _ in range(10):
        assert not monitor.update(near_cmd, pos).tripped


def test_frozen_readback_ignores_gripper_slots() -> None:
    monitor = StallMonitor(
        StallConfig(frozen_steps=2, encoder_noise_eps=1e-4, settle_tolerance=0.05)
    )
    cmd = np.zeros(14)
    cmd[6] = 0.0
    cmd[13] = 0.0
    pos = np.zeros(14)
    pos[6] = 1.0
    pos[13] = 1.0
    monitor.reset(pos)

    for _ in range(10):
        verdict = monitor.update(cmd, pos)
        assert not verdict.tripped


def test_sustained_effort_trips_on_arm_joints_and_ignores_grippers() -> None:
    monitor = StallMonitor(
        StallConfig(
            frozen_steps=None,
            effort_ceiling=12.0,
            effort_steps=3,
        )
    )
    cmd = np.zeros(14)
    pos = np.zeros(14)

    # Raw gripper efforts (e.g., 73, -91) must never false-trip.
    gripper_eff = np.zeros(14)
    gripper_eff[6] = 73.0
    gripper_eff[13] = -91.0
    for _ in range(10):
        verdict = monitor.update(cmd, pos, effort=gripper_eff)
        assert not verdict.tripped

    # Transient spike below effort_steps resets on a normal step.
    arm_eff = np.zeros(14)
    arm_eff[8] = -18.906
    assert not monitor.update(cmd, pos, effort=arm_eff).tripped
    assert not monitor.update(cmd, pos, effort=arm_eff).tripped
    assert not monitor.update(cmd, pos, effort=np.zeros(14)).tripped

    # 3 consecutive steps above ceiling trips on the worst arm slot.
    assert not monitor.update(cmd, pos, effort=arm_eff).tripped
    assert not monitor.update(cmd, pos, effort=arm_eff).tripped
    verdict = monitor.update(cmd, pos, effort=arm_eff)

    assert verdict.tripped is True
    assert verdict.reason == "sustained_effort_limit"
    assert verdict.worst_slot == 8
    assert verdict.max_abs_effort == pytest.approx(18.906)
    assert "3 consecutive steps" in verdict.detail


def test_reset_clears_counters_and_both_detectors_can_be_disabled() -> None:
    monitor = StallMonitor(StallConfig(frozen_steps=2, effort_ceiling=5.0, effort_steps=2))
    cmd = np.zeros(14)
    cmd[0] = 0.5
    pos = np.zeros(14)
    eff = np.zeros(14)
    eff[0] = 9.0
    monitor.reset(pos)
    assert not monitor.update(cmd, pos, effort=eff).tripped
    monitor.reset()
    # After bare reset(), baseline is cleared so 1 step does not trip.
    assert not monitor.update(cmd, pos, effort=eff).tripped

    disabled = StallMonitor(StallConfig(frozen_steps=None, effort_ceiling=None))
    for _ in range(10):
        assert not disabled.update(cmd, pos, effort=eff).tripped


def test_frozen_readback_takes_precedence_when_both_detectors_trip() -> None:
    monitor = StallMonitor(StallConfig(frozen_steps=2, effort_ceiling=5.0, effort_steps=2))
    cmd = np.zeros(14)
    cmd[0] = 0.5
    pos = np.zeros(14)
    eff = np.zeros(14)
    eff[7] = 10.0
    monitor.reset(pos)

    assert not monitor.update(cmd, pos, effort=eff).tripped
    verdict = monitor.update(cmd, pos, effort=eff)

    assert verdict.tripped is True
    assert verdict.reason == "joint_readback_frozen"
    assert verdict.worst_slot == 0
    assert verdict.max_abs_effort == pytest.approx(10.0)
