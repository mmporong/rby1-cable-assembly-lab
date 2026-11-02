from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from rby1_cable_assembly.height_controller import (
    ARM_DOF,
    CLEARANCE_POSTURE_TOLERANCE_RAD,
    CONTROLLED_DOF,
    TASK_DOF,
    bounded_posture_targets,
    bounded_joint_targets,
    clearance_posture_mask,
    coupled_control_mask,
    controller_motion_snapshot,
    controller_state_snapshot,
    controller_config,
    controlled_joint_ids,
    coupled_dls_step,
    initial_clearance_joint_positions,
    stack_bimanual_jacobian,
    vertical_lift_mask,
    vertical_only_twist,
)
from rby1_cable_assembly.height_baseline import _arguments, case_report, rewrite_height_report


def _problem(batch: int = 1):
    jacobian = np.zeros((batch, TASK_DOF, CONTROLLED_DOF), dtype=np.float64)
    jacobian[:, :, :TASK_DOF] = np.eye(TASK_DOF, dtype=np.float64)
    twist = np.zeros((batch, TASK_DOF), dtype=np.float64)
    current = np.zeros((batch, CONTROLLED_DOF), dtype=np.float64)
    preferred = current.copy()
    limits = np.tile(np.asarray((-2.0, 2.0), dtype=np.float64), (batch, CONTROLLED_DOF, 1))
    return jacobian, twist, current, preferred, limits


def _solve(jacobian, twist, current, preferred, limits, **overrides):
    values = {
        "damping": 0.01,
        "max_joint_delta_rad": 0.5,
        "nullspace_gain": 0.1,
        "joint_limit_margin_rad": 0.0,
    }
    values.update(overrides)
    return coupled_dls_step(
        jacobian, twist, current, preferred, limits, **values
    )


def test_controlled_joint_ids_has_exact_coupled_order():
    assert controlled_joint_ids(range(6), range(6, 13), range(13, 20)) == tuple(range(20))


@pytest.mark.parametrize(
    "groups",
    [
        (range(5), range(5, 12), range(12, 19)),
        (range(6), range(6, 13), range(12, 19)),
    ],
)
def test_controlled_joint_ids_rejects_wrong_count_or_overlap(groups):
    with pytest.raises(ValueError):
        controlled_joint_ids(*groups)


def test_stack_bimanual_jacobian_preserves_physx_rows_and_joint_order():
    source = np.arange(2 * 4 * 6 * 24, dtype=np.float32).reshape(2, 4, 6, 24)
    ids = tuple(range(2, 22))
    result = stack_bimanual_jacobian(source, 1, 3, ids)
    assert result.shape == (2, 12, 20)
    assert np.array_equal(result[:, :6], np.take(source[:, 1], ids, axis=2))
    assert np.array_equal(result[:, 6:], np.take(source[:, 3], ids, axis=2))


def test_coupled_dls_solves_both_hands_and_uses_redundant_nullspace():
    jacobian, twist, current, preferred, limits = _problem()
    twist[0, :3] = (0.02, -0.01, 0.03)
    twist[0, 6:9] = (-0.04, 0.02, 0.01)
    preferred[0, 15] = 0.4
    delta = _solve(jacobian, twist, current, preferred, limits)
    assert np.allclose(
        delta[0, :12], twist[0] / (1.0 + 0.01**2), atol=1.0e-9, rtol=0
    )
    assert delta[0, 15] == pytest.approx(0.04)


def test_nullspace_posture_has_no_first_order_task_space_leakage():
    jacobian, twist, current, preferred, limits = _problem()
    singular_values = np.linspace(0.175, 1.0, TASK_DOF)
    jacobian[0, :, :TASK_DOF] = np.diag(singular_values)
    preferred[0, :TASK_DOF] = np.linspace(-2.0, 2.0, TASK_DOF)
    delta = _solve(
        jacobian,
        twist,
        current,
        preferred,
        limits,
        damping=0.1,
        nullspace_gain=0.05,
    )
    task_leakage = jacobian @ delta[:, :, None]
    assert np.linalg.norm(task_leakage) < 1.0e-12


def test_coupled_dls_applies_one_common_scale_for_step_bound():
    jacobian, twist, current, preferred, limits = _problem()
    twist[0, 0], twist[0, 1] = 2.0, -1.0
    delta = _solve(
        jacobian,
        twist,
        current,
        preferred,
        limits,
        max_joint_delta_rad=0.1,
    )
    assert np.abs(delta).max() == pytest.approx(0.1)
    assert delta[0, 0] / delta[0, 1] == pytest.approx(-2.0)


def test_coupled_dls_respects_directional_joint_and_effort_headroom():
    jacobian, twist, current, preferred, limits = _problem()
    current[0, 0] = 0.95
    limits[0, 0] = (-1.0, 1.0)
    twist[0, 0], twist[0, 1] = 0.5, 0.25
    headroom = np.full_like(current, 0.2)
    headroom[0, 0] = 0.03
    delta = _solve(
        jacobian,
        twist,
        current,
        preferred,
        limits,
        position_headroom=headroom,
        nullspace_gain=0.0,
    )
    assert delta[0, 0] == pytest.approx(0.03)
    assert delta[0, 1] == pytest.approx(0.015)
    assert np.all(current + delta <= limits[:, :, 1] + 1.0e-12)


def test_coupled_dls_reports_actual_scale_headroom_and_singular_value():
    jacobian, twist, current, preferred, limits = _problem()
    twist[0, 0] = 0.5
    headroom = np.full_like(current, 0.2)
    headroom[0, 0] = 0.03
    delta, diagnostics = _solve(
        jacobian,
        twist,
        current,
        preferred,
        limits,
        position_headroom=headroom,
        nullspace_gain=0.0,
        return_diagnostics=True,
    )
    assert delta[0, 0] == pytest.approx(0.03)
    assert diagnostics["common_scale"][0] == pytest.approx(0.060006, rel=1.0e-4)
    assert diagnostics["minimum_position_headroom_rad"][0] == pytest.approx(0.03)
    assert diagnostics["minimum_position_headroom_joint_index"][0] == 0
    assert diagnostics["jacobian_minimum_singular_value"][0] == pytest.approx(1.0)


def test_controller_state_keeps_uncomputed_coupled_fields_none_during_lift():
    state = controller_state_snapshot(
        clearance_posture_reached=np.asarray([False]),
        pregrasp_lift_reached=np.asarray([False]),
        vertical_lift_active=np.asarray([False]),
        coupled_control_active=np.asarray([False]),
        controlled_joint_current=np.zeros((1, CONTROLLED_DOF)),
        controlled_joint_targets=np.ones((1, CONTROLLED_DOF)),
        coupled_diagnostics=None,
    )
    assert state["controlled_joint_current_rad"].shape == (1, CONTROLLED_DOF)
    assert state["controlled_joint_targets_rad"].shape == (1, CONTROLLED_DOF)
    assert state["clearance_posture_reached"].tolist() == [False]
    assert state["vertical_lift_active"].tolist() == [False]
    assert state["minimum_position_headroom_rad"] is None
    assert state["minimum_position_headroom_joint_index"] is None
    assert state["common_scale"] is None
    assert state["jacobian_minimum_singular_value"] is None
    assert state["joint_limit_recovery_active"] is None
    assert state["outward_saturated_joint_count"] is None


def test_motion_snapshot_compares_commanded_and_measured_jacobian_motion():
    jacobian = np.zeros((1, TASK_DOF, CONTROLLED_DOF), dtype=np.float64)
    jacobian[:, :, :TASK_DOF] = np.eye(TASK_DOF)
    commanded = np.zeros((1, CONTROLLED_DOF), dtype=np.float64)
    commanded[0, 0] = 0.02
    before = np.zeros((1, CONTROLLED_DOF), dtype=np.float64)
    after = before.copy()
    after[0, 0] = 0.012
    before_ee = np.zeros((1, 2, 3), dtype=np.float64)
    after_ee = before_ee.copy()
    after_ee[0, 0, 0] = 0.011
    motion = controller_motion_snapshot(
        {
            "desired_twist": np.ones((1, TASK_DOF)),
            "jacobian": jacobian,
            "commanded_joint_delta": commanded,
            "gravity_torque": np.full((1, CONTROLLED_DOF), 2.0),
            "gravity_position_bias": np.full((1, CONTROLLED_DOF), 0.001),
            "joint_current_before": before,
            "ee_position_before": before_ee,
        },
        joint_current_after=after,
        ee_position_after=after_ee,
        ee_rotation_delta=np.zeros((1, 2, 3)),
    )
    assert motion["predicted_task_delta_from_command"][0, 0] == pytest.approx(0.02)
    assert motion["measured_joint_delta_rad"][0, 0] == pytest.approx(0.012)
    assert motion["predicted_task_delta_from_measured_joint_delta"][0, 0] == pytest.approx(0.012)
    assert motion["actual_ee_position_delta_m"][0, 0, 0] == pytest.approx(0.011)
    assert motion["gravity_position_bias_rad"][0, 0] == pytest.approx(0.001)


def test_motion_snapshot_keeps_all_unmeasured_fields_none():
    assert all(
        value is None
        for value in controller_motion_snapshot(
            None,
            joint_current_after=np.zeros((1, CONTROLLED_DOF)),
            ee_position_after=np.zeros((1, 2, 3)),
            ee_rotation_delta=np.zeros((1, 2, 3)),
        ).values()
    )


def test_stationary_joint_at_limit_does_not_freeze_other_joints():
    jacobian, twist, current, preferred, limits = _problem()
    current[0, 19] = 2.0
    preferred[0, 19] = 2.0
    twist[0, 0] = 0.1
    delta = _solve(jacobian, twist, current, preferred, limits)
    assert delta[0, 0] > 0.09
    assert delta[0, 19] == 0.0


def test_outward_saturated_joint_is_removed_without_freezing_other_joints():
    jacobian, twist, current, preferred, limits = _problem()
    limits[0, 0] = (-1.0, 1.0)
    current[0, 0] = -1.001
    twist[0, 0] = -0.1
    twist[0, 1] = 0.1
    original = current.copy()
    delta, diagnostics = _solve(
        jacobian,
        twist,
        current,
        preferred,
        limits,
        max_joint_delta_rad=0.01,
        nullspace_gain=0.0,
        return_diagnostics=True,
    )
    targets = bounded_joint_targets(
        current,
        delta,
        limits,
        joint_limit_margin_rad=1.0e-4,
    )
    assert np.array_equal(current, original)
    assert delta[0, 0] == 0.0
    assert delta[0, 1] > 0.009
    assert targets[0, 0] == pytest.approx(-0.9999)
    assert np.all(targets >= limits[:, :, 0])
    assert np.all(targets <= limits[:, :, 1])
    assert diagnostics["joint_limit_recovery_active"].tolist() == [True]
    assert diagnostics["outward_saturated_joint_count"].tolist() == [1]


def test_coupled_dls_rejects_overshoot_larger_than_one_controller_step():
    jacobian, twist, current, preferred, limits = _problem()
    current[0, 0] = -2.02
    limits[0, 0] = (-2.0, 2.0)
    with pytest.raises(RuntimeError, match="overshoot"):
        _solve(
            jacobian,
            twist,
            current,
            preferred,
            limits,
            max_joint_delta_rad=0.01,
        )


def test_coupled_dls_rejects_nonfinite_and_out_of_bounds_state():
    jacobian, twist, current, preferred, limits = _problem()
    current[0, 4] = 3.0
    with pytest.raises(RuntimeError, match="posture"):
        _solve(jacobian, twist, current, preferred, limits)
    current[0, 4] = 0.0
    jacobian[0, 0, 0] = np.nan
    with pytest.raises(RuntimeError, match="finite"):
        _solve(jacobian, twist, current, preferred, limits)


def test_controller_config_rejects_all_legacy_pregrasp_gates():
    fallback = SimpleNamespace(dls_damping=0.02, max_joint_delta_rad=0.03)
    for key in (
        "torso_work_joint_positions_rad",
        "left_above_joint_positions_rad",
        "right_above_joint_positions_rad",
    ):
        with pytest.raises(ValueError, match="legacy"):
            controller_config({key: []}, fallback)


def test_controller_config_uses_additive_block_and_frozen_runtime_fallbacks():
    fallback = SimpleNamespace(dls_damping=0.02, max_joint_delta_rad=0.03)
    config = controller_config(
        {"height_coupled_ik": {"nullspace_gain": 0.2}}, fallback
    )
    assert config.damping == 0.02
    assert config.max_joint_delta_rad == 0.03
    assert config.nullspace_gain == 0.2


def test_initial_clearance_uses_the_frozen_collision_screened_arm_posture():
    controller = {
        "initial_clearance_joint_positions_rad": [0.7, 0.0, 0.0, -2.1, 0.0, 1.4, 0.0]
    }
    assert initial_clearance_joint_positions(controller) == (
        0.7, 0.0, 0.0, -2.1, 0.0, 1.4, 0.0
    )


@pytest.mark.parametrize(
    "value",
    [None, [0.0] * 6, [0.0] * 6 + [float("nan")]],
)
def test_initial_clearance_rejects_missing_invalid_or_nonfinite_postures(value):
    controller = {}
    if value is not None:
        controller["initial_clearance_joint_positions_rad"] = value
    with pytest.raises((TypeError, ValueError), match="initial clearance"):
        initial_clearance_joint_positions(controller)


def test_clearance_posture_requires_both_measured_arms_within_three_milliradians():
    target = np.asarray([0.7, 0.0, 0.0, -2.1, 0.0, 1.4, 0.0])
    arms = np.tile(target, (2, 2, 1))
    arms[0, 0, 3] += CLEARANCE_POSTURE_TOLERANCE_RAD - 1.0e-6
    arms[1, 1, 3] += CLEARANCE_POSTURE_TOLERANCE_RAD + 1.0e-6
    assert clearance_posture_mask(
        arms, target, CLEARANCE_POSTURE_TOLERANCE_RAD
    ).tolist() == [True, False]


def test_bounded_posture_targets_preserve_measurement_and_step_to_clearance():
    current = np.zeros((1, 2, ARM_DOF), dtype=np.float64)
    original = current.copy()
    target = np.asarray([0.7, 0.0, 0.0, -2.1, 0.0, 1.4, 0.0])
    result = bounded_posture_targets(current, target, max_joint_delta_rad=0.005)
    assert np.array_equal(current, original)
    assert np.abs(result - current).max() == pytest.approx(0.005)
    assert result[0, 0, 0] == pytest.approx(0.005)
    assert result[0, 1, 3] == pytest.approx(-0.005)


def test_clearance_gate_precedes_vertical_lift_and_coupled_approach():
    phases = np.asarray([0, 0, 0, 1, 3, 4])
    clearance_reached = np.asarray([False, True, True, False, False, True])
    lift_reached = np.asarray([True, False, True, False, False, True])
    active = coupled_control_mask(
        phases,
        clearance_reached,
        pregrasp_phase=0,
        align_phase=3,
    )
    assert active.tolist() == [False, True, True, True, True, False]
    assert vertical_lift_mask(
        phases,
        clearance_reached,
        lift_reached,
        pregrasp_phase=0,
    ).tolist() == [False, True, False, False, False, False]


def test_vertical_only_twist_removes_xy_and_rotation_for_both_hands():
    twist = np.arange(24, dtype=np.float64).reshape(2, TASK_DOF)
    result = vertical_only_twist(twist, np.asarray([True, False]))
    assert result[0].tolist() == [0.0, 0.0, 2.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, 8.0, 0.0, 0.0, 0.0]
    assert np.array_equal(result[1], twist[1])


def test_height_cli_case_selection_is_unambiguous(tmp_path):
    common = [
        "--source-root", str(tmp_path), "--layout-config", str(tmp_path / "task.json"),
        "--output-dir", str(tmp_path / "out"),
    ]
    assert _arguments(common).case_index == 0
    by_id = _arguments([*common, "--case-id", "height-example"])
    assert by_id.case_id == "height-example"
    assert by_id.case_index is None
    with pytest.raises(SystemExit):
        _arguments([*common, "--case-id", "height-example", "--case-index", "1"])


def test_height_report_replaces_nominal_claims_without_inventing_success(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps({
        "artifact_type": "nominal",
        "cable_mode": "physical",
        "nominal_controller_task_success": False,
        "physical_cable": {"condition": "nominal"},
    }), encoding="utf-8")
    case = SimpleNamespace(
        case_id="height-example",
        split="train",
        plug_support_top_world_m=(0.4, -0.24, 0.68),
        adapter_support_top_world_m=(0.4, 0.24, 0.72),
        assembly_frame_origin_world_m=(0.4, 0.0, 0.9),
        pregrasp_clearance_m=0.1,
    )
    rewrite_height_report(
        path,
        case,
        tmp_path / "task.json",
        {
            "scene": {"bench": "measured"},
            "controller": {"controlled_dof": 20},
            "overrides": {"cable_reference_plane_z_m": 0.68},
        },
    )
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["height_variation_executed"] is True
    assert report["height_case_task_success"] is False
    assert report["nominal_controller_task_success"] is None
    assert report["full_height_varying_task_success"] is None
    assert report["height_case"] == case_report(case)
    assert report["runtime_scene"] == {"bench": "measured"}
    assert report["runtime_height_controller"] == {"controlled_dof": 20}
    assert report["runtime_height_overlay"] == {"cable_reference_plane_z_m": 0.68}
    assert report["training_executed"] is False
