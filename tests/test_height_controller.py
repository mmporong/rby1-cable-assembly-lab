from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from rby1_cable_assembly.height_baseline import (
    _arguments,
    case_report,
    rewrite_height_report,
)
from rby1_cable_assembly.height_controller import (
    ALIGN_SETTLE_ANGULAR_ERROR_RAD,
    ALIGN_SETTLE_LINEAR_ERROR_M,
    ALIGNMENT_INTEGRAL_GAIN,
    ARM_DOF,
    CLEARANCE_POSTURE_TOLERANCE_RAD,
    CONTROLLED_DOF,
    INSERT_ARM_MAX_RAW_DELTA_RAD,
    TASK_DOF,
    TORSO_1_CONTROLLED_INDEX,
    alignment_settle_mask,
    bounded_insert_arm_references,
    bounded_joint_targets,
    bounded_persistent_joint_reference,
    bounded_posture_targets,
    clearance_posture_mask,
    controlled_joint_ids,
    controller_config,
    controller_motion_snapshot,
    controller_state_snapshot,
    coupled_control_mask,
    coupled_dls_step,
    coupled_target_saturation_mask,
    initial_clearance_joint_positions,
    stack_bimanual_jacobian,
    suppress_settle_nullspace,
    update_vertical_lift_pose_latch,
    vertical_lift_mask,
    vertical_lift_pose_twist,
    vertical_only_twist,
    workspace_applied_joint_targets,
    workspace_constrained_joint_limits,
    workspace_raw_reference_joint_limits,
)
from rby1_cable_assembly.height_task import HeightCase, derive_case_overrides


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


def _insert_bound_problem(batch: int = 1):
    arm_dof = 2 * ARM_DOF
    current = np.zeros((batch, arm_dof), dtype=np.float64)
    command = np.zeros_like(current)
    reference = np.zeros_like(current)
    limits = np.tile(
        np.asarray((-1.0, 1.0), dtype=np.float64),
        (batch, arm_dof, 1),
    )
    stiffness = np.full_like(current, 100.0)
    gravity = np.zeros_like(current)
    effort = np.full_like(current, 100.0)
    enabled = np.ones(batch, dtype=bool)
    return current, command, reference, limits, stiffness, gravity, effort, enabled


def test_preferred_posture_pull_is_bounded_per_joint():
    from rby1_cable_assembly.height_controller import limited_preferred_posture

    class Tensorish(np.ndarray):
        def clamp(self, low, high):
            return np.clip(self, low, high)

    current = np.array([0.0, 1.0, -1.0]).view(Tensorish)
    preferred = np.array([0.5, 1.001, -2.0]).view(Tensorish)
    limited = limited_preferred_posture(preferred, current, 0.01)
    assert np.allclose(limited, [0.01, 1.001, -1.01])
    assert limited_preferred_posture(preferred, current, None) is preferred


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


def test_workspace_constraint_caps_only_torso_1_on_a_limit_copy():
    physical = np.tile(
        np.asarray((-2.0, 2.0), dtype=np.float64),
        (2, CONTROLLED_DOF, 1),
    )
    original = physical.copy()
    constrained = workspace_constrained_joint_limits(physical, 0.94)
    assert np.array_equal(physical, original)
    assert np.all(constrained[:, TORSO_1_CONTROLLED_INDEX, 1] == 0.94)
    unchanged = np.ones(CONTROLLED_DOF, dtype=bool)
    unchanged[TORSO_1_CONTROLLED_INDEX] = False
    assert np.array_equal(constrained[:, unchanged], physical[:, unchanged])


def test_workspace_constraint_leaves_physical_limit_when_disabled():
    physical = np.tile(
        np.asarray((-2.0, 2.0), dtype=np.float64),
        (1, CONTROLLED_DOF, 1),
    )
    constrained = workspace_constrained_joint_limits(physical, None)
    assert np.array_equal(constrained, physical)
    assert constrained is not physical


def test_workspace_raw_limit_reserves_only_positive_gravity_bias():
    physical = np.tile(
        np.asarray((-2.0, 2.0), dtype=np.float64),
        (2, CONTROLLED_DOF, 1),
    )
    gravity_bias = np.zeros((2, CONTROLLED_DOF), dtype=np.float64)
    gravity_bias[0, TORSO_1_CONTROLLED_INDEX] = 0.0055
    gravity_bias[1, TORSO_1_CONTROLLED_INDEX] = -0.0055
    original_limits = physical.copy()
    original_bias = gravity_bias.copy()

    raw_limits = workspace_raw_reference_joint_limits(
        physical, 0.94, gravity_bias
    )

    assert raw_limits[0, TORSO_1_CONTROLLED_INDEX, 1] == pytest.approx(0.9345)
    assert raw_limits[1, TORSO_1_CONTROLLED_INDEX, 1] == pytest.approx(0.94)
    unchanged = np.ones(CONTROLLED_DOF, dtype=bool)
    unchanged[TORSO_1_CONTROLLED_INDEX] = False
    assert np.array_equal(raw_limits[:, unchanged], physical[:, unchanged])
    assert np.array_equal(physical, original_limits)
    assert np.array_equal(gravity_bias, original_bias)


def test_raw_limits_reserve_all_joint_bias_signs_without_mutating_inputs():
    physical = np.tile(
        np.asarray((-2.0, 2.0), dtype=np.float64),
        (3, CONTROLLED_DOF, 1),
    )
    magnitude = np.linspace(0.0001, 0.002, CONTROLLED_DOF)
    gravity_bias = np.stack(
        (magnitude, -magnitude, np.zeros(CONTROLLED_DOF)), axis=0
    )
    original_limits = physical.copy()
    original_bias = gravity_bias.copy()

    reserved = workspace_raw_reference_joint_limits(
        physical, None, gravity_bias
    )

    assert np.allclose(reserved[0, :, 0], physical[0, :, 0])
    assert np.allclose(reserved[0, :, 1], physical[0, :, 1] - magnitude)
    assert np.allclose(reserved[1, :, 0], physical[1, :, 0] + magnitude)
    assert np.allclose(reserved[1, :, 1], physical[1, :, 1])
    assert np.array_equal(reserved[2], physical[2])
    assert np.all(reserved[0, :, 1] + gravity_bias[0] <= physical[0, :, 1])
    assert np.all(reserved[1, :, 0] + gravity_bias[1] >= physical[1, :, 0])
    assert np.array_equal(physical, original_limits)
    assert np.array_equal(gravity_bias, original_bias)


def test_workspace_final_drive_cap_changes_only_torso_1_on_a_copy():
    applied = np.arange(2 * CONTROLLED_DOF, dtype=np.float64).reshape(
        2, CONTROLLED_DOF
    )
    applied[:, TORSO_1_CONTROLLED_INDEX] = (0.9455, 0.8)
    original = applied.copy()

    capped = workspace_applied_joint_targets(applied, 0.94)

    assert capped[:, TORSO_1_CONTROLLED_INDEX].tolist() == [0.94, 0.8]
    unchanged = np.ones(CONTROLLED_DOF, dtype=bool)
    unchanged[TORSO_1_CONTROLLED_INDEX] = False
    assert np.array_equal(capped[:, unchanged], applied[:, unchanged])
    assert np.array_equal(applied, original)


def test_workspace_positive_bias_reservation_reaches_but_never_exceeds_drive_cap():
    physical = np.tile(
        np.asarray((-2.0, 2.0), dtype=np.float64),
        (1, CONTROLLED_DOF, 1),
    )
    gravity_bias = np.zeros((1, CONTROLLED_DOF), dtype=np.float64)
    gravity_bias[0, TORSO_1_CONTROLLED_INDEX] = 0.0055
    raw_limits = workspace_raw_reference_joint_limits(
        physical, 0.94, gravity_bias
    )
    raw_reference = np.zeros((1, CONTROLLED_DOF), dtype=np.float64)
    raw_reference[0, TORSO_1_CONTROLLED_INDEX] = raw_limits[
        0, TORSO_1_CONTROLLED_INDEX, 1
    ]
    applied = workspace_applied_joint_targets(
        raw_reference + gravity_bias, 0.94
    )
    assert applied[0, TORSO_1_CONTROLLED_INDEX] == pytest.approx(0.94)


def test_torso_1_workspace_boundary_recovers_without_freezing_other_joints():
    jacobian, twist, current, preferred, physical = _problem()
    limits = workspace_constrained_joint_limits(physical, 0.94)
    current[0, TORSO_1_CONTROLLED_INDEX] = 0.94
    twist[0, 0] = 0.1
    jacobian[0, 0, :] = 0.0
    jacobian[0, 0, 0] = 1.0
    preferred[0, TORSO_1_CONTROLLED_INDEX] = 1.2
    delta = _solve(jacobian, twist, current, preferred, limits)
    targets = bounded_joint_targets(
        current,
        delta,
        limits,
        joint_limit_margin_rad=1.0e-4,
    )
    assert delta[0, 0] > 0.09
    assert delta[0, TORSO_1_CONTROLLED_INDEX] <= 0.0
    assert targets[0, TORSO_1_CONTROLLED_INDEX] == pytest.approx(0.9399)


def test_saturated_joint_is_removed_and_reduced_jacobian_retracks_task():
    jacobian, twist, current, preferred, physical = _problem()
    jacobian[:] = 0.0
    jacobian[0, 0, 0] = 1.0
    jacobian[0, 0, TORSO_1_CONTROLLED_INDEX] = 1.0
    twist[0, 0] = 0.1
    limits = workspace_constrained_joint_limits(physical, 0.94)
    current[0, TORSO_1_CONTROLLED_INDEX] = 0.94
    originals = tuple(
        value.copy() for value in (jacobian, twist, current, preferred, limits)
    )

    delta, diagnostics = _solve(
        jacobian,
        twist,
        current,
        preferred,
        limits,
        nullspace_gain=0.0,
        return_diagnostics=True,
    )

    assert delta[0, TORSO_1_CONTROLLED_INDEX] == 0.0
    assert delta[0, 0] == pytest.approx(0.1 / (1.0 + 0.01**2))
    assert (jacobian @ delta[..., None])[0, 0, 0] == pytest.approx(
        0.1 / (1.0 + 0.01**2)
    )
    assert diagnostics["outward_saturated_joint_count"].tolist() == [1]
    assert diagnostics["joint_limit_active_set_iterations"].tolist() == [1]
    for value, original in zip(
        (jacobian, twist, current, preferred, limits), originals, strict=True
    ):
        assert np.array_equal(value, original)


def test_align_target_saturation_holds_boundary_and_retracks_with_free_joint():
    jacobian, twist, current, preferred, physical = _problem()
    jacobian[:] = 0.0
    jacobian[0, 0, 0] = 1.0
    jacobian[0, 0, TORSO_1_CONTROLLED_INDEX] = 1.0
    twist[0, 0] = 0.1
    gravity_bias = np.zeros_like(current)
    gravity_bias[0, TORSO_1_CONTROLLED_INDEX] = 0.0055
    limits = workspace_raw_reference_joint_limits(
        physical, 0.94, gravity_bias
    )
    raw_upper = limits[0, TORSO_1_CONTROLLED_INDEX, 1]
    current[0, TORSO_1_CONTROLLED_INDEX] = raw_upper - 0.001
    preferred[:] = current
    headroom = np.full_like(current, 0.005)
    headroom[0, 0] = 0.004
    originals = tuple(
        value.copy()
        for value in (
            jacobian,
            twist,
            current,
            preferred,
            limits,
            headroom,
        )
    )

    legacy_delta = _solve(
        jacobian,
        twist,
        current,
        preferred,
        limits,
        max_joint_delta_rad=0.005,
        nullspace_gain=0.0,
        position_headroom=headroom,
    )
    delta, diagnostics = _solve(
        jacobian,
        twist,
        current,
        preferred,
        limits,
        max_joint_delta_rad=0.005,
        nullspace_gain=0.0,
        position_headroom=headroom,
        target_saturation_active=True,
        return_diagnostics=True,
    )
    raw_target = current + delta
    applied_target = workspace_applied_joint_targets(
        raw_target + gravity_bias, 0.94
    )

    assert legacy_delta[0, 0] == pytest.approx(0.001)
    assert legacy_delta[0, TORSO_1_CONTROLLED_INDEX] == pytest.approx(0.001)
    assert delta[0, TORSO_1_CONTROLLED_INDEX] == pytest.approx(0.001)
    assert raw_target[0, TORSO_1_CONTROLLED_INDEX] == pytest.approx(raw_upper)
    assert applied_target[0, TORSO_1_CONTROLLED_INDEX] == pytest.approx(0.94)
    assert delta[0, 0] == pytest.approx(0.004)
    assert (jacobian @ delta[..., None])[0, 0, 0] == pytest.approx(0.005)
    assert np.all(np.abs(delta) <= 0.005 + 1.0e-12)
    assert np.all(np.abs(delta) <= headroom + 1.0e-12)
    assert diagnostics["target_saturated_joint_count"].tolist() == [1]
    assert diagnostics["outward_saturated_joint_count"].tolist() == [0]
    assert diagnostics["joint_limit_active_set_iterations"].tolist() == [1]
    assert diagnostics["fixed_joint_mask"][0, TORSO_1_CONTROLLED_INDEX]
    assert diagnostics["scaled_free_joint_delta_rad"][
        0, TORSO_1_CONTROLLED_INDEX
    ] == pytest.approx(0.0)
    assert diagnostics["scaled_free_joint_delta_rad"][0, 0] == pytest.approx(0.004)
    for value, original in zip(
        (jacobian, twist, current, preferred, limits, headroom),
        originals,
        strict=True,
    ):
        assert np.array_equal(value, original)


def test_boundary_hold_is_not_counted_as_measured_task_motion():
    jacobian, twist, current, preferred, limits = _problem()
    jacobian[:] = 0.0
    jacobian[0, 0, 0] = 1.0
    jacobian[0, 0, 1] = 1.0
    twist[0, 0] = 0.002
    limits[0, 1] = (-1.0, 1.0)
    current[0, 1] = 0.9998
    preferred[:] = current
    originals = tuple(
        value.copy() for value in (jacobian, twist, current, preferred, limits)
    )

    delta, diagnostics = _solve(
        jacobian,
        twist,
        current,
        preferred,
        limits,
        max_joint_delta_rad=0.005,
        nullspace_gain=0.0,
        target_saturation_active=True,
        return_diagnostics=True,
    )

    assert delta[0, 1] == pytest.approx(0.0002)
    assert current[0, 1] + delta[0, 1] == pytest.approx(1.0)
    assert delta[0, 0] == pytest.approx(0.002 / (1.0 + 0.01**2))
    assert diagnostics["target_saturated_joint_count"].tolist() == [1]
    # If the held joint does not physically move, the free joint still tracks
    # the full task request instead of leaving a boundary-current offset.
    assert delta[0, 0] == pytest.approx(0.0019998, abs=1.0e-7)
    for value, original in zip(
        (jacobian, twist, current, preferred, limits), originals, strict=True
    ):
        assert np.array_equal(value, original)


def test_insert_arm_bounds_are_noninsert_noop_and_preserve_inputs():
    values = list(_insert_bound_problem(batch=2))
    current, command, reference, limits, stiffness, gravity, effort, enabled = values
    command[:] = 2.0
    reference[:] = -2.0
    enabled[:] = False
    originals = tuple(value.copy() for value in values)

    bounded_command, bounded_reference, diagnostics = (
        bounded_insert_arm_references(
            current=current,
            command=command,
            stored_reference=reference,
            physical_limits=limits,
            stiffness=stiffness,
            gravity=gravity,
            effort_limits=effort,
            enabled=enabled,
        )
    )

    assert np.array_equal(bounded_command, command)
    assert np.array_equal(bounded_reference, reference)
    assert diagnostics["insert_arm_raw_cap_active"].tolist() == [False, False]
    assert diagnostics["insert_arm_command_clamped_joint_count"].tolist() == [0, 0]
    assert diagnostics["insert_arm_reference_clamped_joint_count"].tolist() == [0, 0]
    for value, original in zip(values, originals, strict=True):
        assert np.array_equal(value, original)


def test_insert_arm_bounds_reserve_gravity_and_clamp_references_independently():
    values = list(_insert_bound_problem())
    current, command, reference, limits, stiffness, gravity, effort, enabled = values
    current[0, 0] = 0.899
    gravity[0, 0] = 10.0
    command[0, 0] = 2.0
    reference[0, 0] = 0.95
    current[0, 1] = -0.899
    gravity[0, 1] = -10.0
    command[0, 1] = -2.0
    reference[0, 1] = -0.95
    command[0, 2] = 0.02
    reference[0, 2] = -0.02
    originals = tuple(value.copy() for value in values)

    bounded_command, bounded_reference, diagnostics = (
        bounded_insert_arm_references(
            current=current,
            command=command,
            stored_reference=reference,
            physical_limits=limits,
            stiffness=stiffness,
            gravity=gravity,
            effort_limits=effort,
            enabled=enabled,
        )
    )

    assert bounded_command[0, 0] == pytest.approx(0.9)
    assert bounded_reference[0, 0] == pytest.approx(0.9)
    assert bounded_command[0, 1] == pytest.approx(-0.9)
    assert bounded_reference[0, 1] == pytest.approx(-0.9)
    assert bounded_command[0, 2] == pytest.approx(INSERT_ARM_MAX_RAW_DELTA_RAD)
    assert bounded_reference[0, 2] == pytest.approx(-INSERT_ARM_MAX_RAW_DELTA_RAD)
    assert diagnostics["insert_arm_gravity_position_bias_rad"][0, 0] == pytest.approx(0.1)
    assert diagnostics["insert_arm_gravity_position_bias_rad"][0, 1] == pytest.approx(-0.1)
    assert diagnostics["insert_arm_raw_upper_rad"][0, 0] == pytest.approx(0.9)
    assert diagnostics["insert_arm_raw_lower_rad"][0, 1] == pytest.approx(-0.9)
    assert np.array_equal(
        diagnostics["insert_arm_joint_current_before_rad"], current
    )
    assert np.array_equal(
        diagnostics["insert_arm_raw_command_after_rad"], bounded_command
    )
    assert np.array_equal(
        diagnostics["insert_arm_stored_reference_after_rad"], bounded_reference
    )
    state = controller_state_snapshot(
        clearance_posture_reached=np.asarray([True]),
        pregrasp_lift_reached=np.asarray([True]),
        vertical_lift_active=np.asarray([False]),
        coupled_control_active=np.asarray([False]),
        controlled_joint_current=np.zeros((1, CONTROLLED_DOF)),
        controlled_joint_targets=np.zeros((1, CONTROLLED_DOF)),
        coupled_diagnostics=diagnostics,
    )
    assert state["insert_arm_raw_cap_active"].tolist() == [True]
    assert np.array_equal(
        state["insert_arm_raw_command_after_rad"], bounded_command
    )
    for value, original in zip(values, originals, strict=True):
        assert np.array_equal(value, original)


def test_insert_arm_bounds_honor_smaller_effort_headroom():
    current, command, reference, limits, stiffness, gravity, effort, enabled = (
        _insert_bound_problem()
    )
    gravity[:] = 10.0
    effort[:] = 10.2
    command[:] = 1.0
    reference[:] = -1.0

    bounded_command, bounded_reference, diagnostics = (
        bounded_insert_arm_references(
            current=current,
            command=command,
            stored_reference=reference,
            physical_limits=limits,
            stiffness=stiffness,
            gravity=gravity,
            effort_limits=effort,
            enabled=enabled,
        )
    )

    assert np.allclose(bounded_command, 0.002)
    assert np.allclose(bounded_reference, -0.002)
    assert np.allclose(diagnostics["insert_arm_position_headroom_rad"], 0.002)
    assert diagnostics["insert_arm_minimum_position_headroom_rad"][0] == pytest.approx(
        0.002
    )


def test_alignment_reference_enters_bumpless_then_accumulates_free_primary_delta():
    current = np.zeros((1, CONTROLLED_DOF), dtype=np.float64)
    limits = np.tile(
        np.asarray((-0.02, 0.02), dtype=np.float64),
        (1, CONTROLLED_DOF, 1),
    )
    headroom = np.full_like(current, 0.005)
    base_targets = current.copy()
    base_targets[0, 0] = 0.001
    free_primary = np.zeros_like(current)
    free_primary[0, 0] = 0.001
    fixed = np.zeros_like(current, dtype=bool)
    enabled = np.asarray([True])
    originals = tuple(
        value.copy()
        for value in (
            current,
            limits,
            headroom,
            base_targets,
            free_primary,
            fixed,
            enabled,
        )
    )

    targets, reference, active, previous_fixed, diagnostics = (
        bounded_persistent_joint_reference(
            reference=current,
            active=np.asarray([False]),
            previous_fixed_mask=fixed,
            current=current,
            bounded_targets=base_targets,
            free_primary_delta=free_primary,
            fixed_mask=fixed,
            enabled=enabled,
            reset=np.asarray([False]),
            position_limits=limits,
            position_headroom=headroom,
            gain=ALIGNMENT_INTEGRAL_GAIN,
            max_joint_delta_rad=0.005,
        )
    )

    assert np.array_equal(targets, base_targets)
    assert np.array_equal(reference, base_targets)
    assert active.tolist() == [True]
    assert diagnostics["alignment_integral_reinitialized"].tolist() == [True]
    assert diagnostics["alignment_integral_free_joint_count"].tolist() == [0]

    targets, reference, active, previous_fixed, diagnostics = (
        bounded_persistent_joint_reference(
            reference=reference,
            active=active,
            previous_fixed_mask=previous_fixed,
            current=current,
            bounded_targets=base_targets,
            free_primary_delta=free_primary,
            fixed_mask=fixed,
            enabled=enabled,
            reset=np.asarray([False]),
            position_limits=limits,
            position_headroom=headroom,
            gain=ALIGNMENT_INTEGRAL_GAIN,
            max_joint_delta_rad=0.005,
        )
    )

    assert targets[0, 0] == pytest.approx(0.00125)
    assert reference[0, 0] == pytest.approx(0.00125)
    assert diagnostics["alignment_integral_reinitialized"].tolist() == [False]
    assert diagnostics["alignment_integral_free_joint_count"].tolist() == [20]
    state = controller_state_snapshot(
        clearance_posture_reached=np.asarray([True]),
        pregrasp_lift_reached=np.asarray([True]),
        vertical_lift_active=np.asarray([False]),
        coupled_control_active=np.asarray([True]),
        controlled_joint_current=current,
        controlled_joint_targets=targets,
        coupled_diagnostics=diagnostics,
    )
    assert state["alignment_integral_active"].tolist() == [True]
    assert state["alignment_integral_reference_rad"][0, 0] == pytest.approx(
        0.00125
    )
    for value, original in zip(
        (current, limits, headroom, base_targets, free_primary, fixed, enabled),
        originals,
        strict=True,
    ):
        assert np.array_equal(value, original)


def test_alignment_reference_rebases_fixed_state_changes_without_integrating_axis():
    current = np.zeros((1, CONTROLLED_DOF), dtype=np.float64)
    limits = np.tile(
        np.asarray((-0.02, 0.02), dtype=np.float64),
        (1, CONTROLLED_DOF, 1),
    )
    headroom = np.full_like(current, 0.005)
    base_targets = current.copy()
    base_targets[0, 0] = 0.001
    reference = current.copy()
    reference[0, 0] = 0.003
    free_primary = np.zeros_like(current)
    free_primary[0, 0] = 0.005
    previous_fixed = np.zeros_like(current, dtype=bool)
    fixed = previous_fixed.copy()
    fixed[0, 0] = True

    targets, reference, active, previous_fixed, diagnostics = (
        bounded_persistent_joint_reference(
            reference=reference,
            active=np.asarray([True]),
            previous_fixed_mask=previous_fixed,
            current=current,
            bounded_targets=base_targets,
            free_primary_delta=free_primary,
            fixed_mask=fixed,
            enabled=np.asarray([True]),
            reset=np.asarray([False]),
            position_limits=limits,
            position_headroom=headroom,
            gain=ALIGNMENT_INTEGRAL_GAIN,
            max_joint_delta_rad=0.005,
        )
    )

    assert targets[0, 0] == pytest.approx(0.001)
    assert reference[0, 0] == pytest.approx(0.001)
    assert diagnostics["alignment_integral_rebased_joint_count"].tolist() == [1]
    assert diagnostics["alignment_integral_free_joint_count"].tolist() == [19]

    free_again = np.zeros_like(fixed)
    targets, reference, active, previous_fixed, diagnostics = (
        bounded_persistent_joint_reference(
            reference=reference,
            active=active,
            previous_fixed_mask=previous_fixed,
            current=current,
            bounded_targets=base_targets,
            free_primary_delta=free_primary,
            fixed_mask=free_again,
            enabled=np.asarray([True]),
            reset=np.asarray([False]),
            position_limits=limits,
            position_headroom=headroom,
            gain=ALIGNMENT_INTEGRAL_GAIN,
            max_joint_delta_rad=0.005,
        )
    )
    assert targets[0, 0] == pytest.approx(0.001)
    assert reference[0, 0] == pytest.approx(0.001)
    assert diagnostics["alignment_integral_rebased_joint_count"].tolist() == [1]
    assert diagnostics["alignment_integral_free_joint_count"].tolist() == [19]


def test_alignment_reference_resets_and_clamps_without_windup():
    current = np.zeros((1, CONTROLLED_DOF), dtype=np.float64)
    limits = np.tile(
        np.asarray((-0.004, 0.004), dtype=np.float64),
        (1, CONTROLLED_DOF, 1),
    )
    headroom = np.full_like(current, 0.003)
    base_targets = current.copy()
    free_primary = np.full_like(current, 0.005)
    fixed = np.zeros_like(current, dtype=bool)
    reference = current.copy()
    active = np.asarray([False])
    previous_fixed = fixed.copy()

    for _ in range(20):
        targets, reference, active, previous_fixed, diagnostics = (
            bounded_persistent_joint_reference(
                reference=reference,
                active=active,
                previous_fixed_mask=previous_fixed,
                current=current,
                bounded_targets=base_targets,
                free_primary_delta=free_primary,
                fixed_mask=fixed,
                enabled=np.asarray([True]),
                reset=np.asarray([False]),
                position_limits=limits,
                position_headroom=headroom,
                gain=ALIGNMENT_INTEGRAL_GAIN,
                max_joint_delta_rad=0.005,
            )
        )
    assert np.all(reference == pytest.approx(0.003))
    assert np.all(targets == pytest.approx(0.003))

    targets, reference, active, previous_fixed, diagnostics = (
        bounded_persistent_joint_reference(
            reference=reference,
            active=active,
            previous_fixed_mask=previous_fixed,
            current=current,
            bounded_targets=base_targets,
            free_primary_delta=free_primary,
            fixed_mask=fixed,
            enabled=np.asarray([True]),
            reset=np.asarray([True]),
            position_limits=limits,
            position_headroom=headroom,
            gain=ALIGNMENT_INTEGRAL_GAIN,
            max_joint_delta_rad=0.005,
        )
    )
    assert np.array_equal(targets, base_targets)
    assert np.array_equal(reference, base_targets)
    assert active.tolist() == [True]
    assert diagnostics["alignment_integral_reinitialized"].tolist() == [True]

    targets, reference, active, previous_fixed, diagnostics = (
        bounded_persistent_joint_reference(
            reference=reference,
            active=active,
            previous_fixed_mask=previous_fixed,
            current=current,
            bounded_targets=base_targets,
            free_primary_delta=free_primary,
            fixed_mask=fixed,
            enabled=np.asarray([False]),
            reset=np.asarray([False]),
            position_limits=limits,
            position_headroom=headroom,
            gain=ALIGNMENT_INTEGRAL_GAIN,
            max_joint_delta_rad=0.005,
        )
    )
    assert np.array_equal(targets, base_targets)
    assert np.array_equal(reference, current)
    assert active.tolist() == [False]
    assert not np.any(previous_fixed)
    assert diagnostics["alignment_integral_active"].tolist() == [False]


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
    assert state["vertical_lift_pose_latch_active"] is None
    assert state["vertical_lift_pose_latch_entered"] is None
    assert state["vertical_lift_target_positions_world_m"] is None
    assert state["vertical_lift_target_quaternions_world_wxyz"] is None
    assert state["vertical_lift_target_saturation_active_set"] is None
    assert state["coupled_target_saturation_active_set"] is None
    assert state["minimum_position_headroom_rad"] is None
    assert state["minimum_position_headroom_joint_index"] is None
    assert state["common_scale"] is None
    assert state["jacobian_minimum_singular_value"] is None
    assert state["joint_limit_recovery_active"] is None
    assert state["outward_saturated_joint_count"] is None
    assert state["target_saturated_joint_count"] is None
    assert state["joint_limit_active_set_iterations"] is None
    assert state["near_alignment_nullspace_disabled"] is None
    assert state["alignment_integral_active"] is None
    assert state["alignment_integral_reinitialized"] is None
    assert state["alignment_integral_rebased_joint_count"] is None
    assert state["alignment_integral_fixed_joint_count"] is None
    assert state["alignment_integral_free_joint_count"] is None
    assert state["alignment_integral_clamped_joint_count"] is None
    assert state["alignment_integral_reference_rad"] is None
    assert state["insert_arm_raw_cap_active"] is None
    assert state["insert_arm_pre_cap_max_abs_command_delta_rad"] is None
    assert state["insert_arm_command_clamped_joint_count"] is None
    assert state["insert_arm_reference_clamped_joint_count"] is None
    assert state["insert_arm_minimum_position_headroom_rad"] is None
    assert state["insert_arm_gravity_position_bias_rad"] is None
    assert state["insert_arm_position_headroom_rad"] is None
    assert state["insert_arm_joint_current_before_rad"] is None
    assert state["insert_arm_raw_command_after_rad"] is None
    assert state["insert_arm_stored_reference_after_rad"] is None
    assert state["insert_arm_raw_lower_rad"] is None
    assert state["insert_arm_raw_upper_rad"] is None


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
    assert config.workspace_torso_1_upper_rad is None


def test_controller_config_accepts_optional_torso_1_workspace_upper_bound():
    fallback = SimpleNamespace(dls_damping=0.02, max_joint_delta_rad=0.03)
    config = controller_config(
        {"height_coupled_ik": {"workspace_torso_1_upper_rad": 0.94}}, fallback
    )
    assert config.workspace_torso_1_upper_rad == pytest.approx(0.94)


def test_height_case_derives_torso_1_workspace_upper_bound():
    task = {
        "task_id": "rj45-v1",
        "plug": {
            "shaft_height_m": 0.02,
            "initial_position_m": [0.0, 0.0, 0.0],
        },
        "socket": {"outer_height_m": 0.04},
        "controller": {
            "initial_clearance_joint_positions_rad": [
                0.7, 0.0, 0.0, -2.1, 0.0, 1.4, 0.0
            ],
            "torso_work_joint_positions_rad": [0.0] * 6,
            "dls_damping": 0.1,
            "max_joint_delta_rad": 0.04,
        },
    }
    case = HeightCase(
        "case",
        "train",
        (0.0, 0.0, 0.7),
        (0.0, 0.0, 0.7),
        (0.0, 0.0, 1.0),
        0.1,
    )
    overrides = derive_case_overrides(case, task)
    coupled = overrides["height_coupled_ik"]
    assert coupled["workspace_torso_1_upper_rad"] == pytest.approx(0.94)
    assert coupled["max_joint_delta_rad"] == pytest.approx(0.04)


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


def test_vertical_lift_pose_latch_captures_once_reenters_and_preserves_inputs():
    positions = np.arange(12, dtype=np.float64).reshape(2, 2, 3) / 10.0
    quaternions = np.asarray(
        [
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            [[0.9, 0.1, 0.0, 0.0], [0.9, 0.0, 0.1, 0.0]],
        ]
    )
    position_latch = np.zeros_like(positions)
    quaternion_latch = np.zeros_like(quaternions)
    active = np.asarray([False, False])
    inputs = (positions, quaternions, position_latch, quaternion_latch, active)
    originals = tuple(
        value.copy()
        for value in inputs
    )

    position_latch, quaternion_latch, active, entered = (
        update_vertical_lift_pose_latch(
            position_latch,
            quaternion_latch,
            active,
            positions,
            quaternions,
            np.asarray([True, False]),
        )
    )
    assert entered.tolist() == [True, False]
    assert active.tolist() == [True, False]
    assert np.array_equal(position_latch[0], positions[0])
    assert np.array_equal(quaternion_latch[0], quaternions[0])

    moved_positions = positions + 10.0
    moved_quaternions = quaternions[:, :, ::-1].copy()
    position_latch, quaternion_latch, active, entered = (
        update_vertical_lift_pose_latch(
            position_latch,
            quaternion_latch,
            active,
            moved_positions,
            moved_quaternions,
            np.asarray([True, True]),
        )
    )
    assert entered.tolist() == [False, True]
    assert active.tolist() == [True, True]
    assert np.array_equal(position_latch[0], positions[0])
    assert np.array_equal(position_latch[1], moved_positions[1])
    assert np.array_equal(quaternion_latch[0], quaternions[0])
    assert np.array_equal(quaternion_latch[1], moved_quaternions[1])

    _, _, active, entered = update_vertical_lift_pose_latch(
        position_latch,
        quaternion_latch,
        active,
        moved_positions,
        moved_quaternions,
        np.asarray([False, False]),
    )
    assert entered.tolist() == [False, False]
    assert active.tolist() == [False, False]
    for value, original in zip(inputs, originals, strict=True):
        assert np.array_equal(value, original)


def test_vertical_lift_pose_twist_closes_xyz_and_rotation_only_for_lift_rows():
    twist = np.arange(24, dtype=np.float64).reshape(2, TASK_DOF)
    current = np.zeros((2, 2, 3), dtype=np.float64)
    target = np.zeros_like(current)
    target[0, 0] = (0.02, -0.003, 0.012)
    target[0, 1] = (-0.02, 0.004, 0.009)
    rotation_error = np.zeros_like(current)
    rotation_error[0, 0] = (0.10, -0.04, -0.09)
    rotation_error[0, 1] = (-0.10, 0.02, 0.09)
    originals = tuple(
        value.copy() for value in (twist, current, target, rotation_error)
    )

    result = vertical_lift_pose_twist(
        twist,
        np.asarray([True, False]),
        current,
        target,
        rotation_error,
    )

    assert result[0].tolist() == pytest.approx(
        [
            0.01,
            -0.003,
            0.01,
            0.08,
            -0.04,
            -0.08,
            -0.01,
            0.004,
            0.009,
            -0.08,
            0.02,
            0.08,
        ]
    )
    assert np.array_equal(result[1], twist[1])
    for value, original in zip(
        (twist, current, target, rotation_error), originals, strict=True
    ):
        assert np.array_equal(value, original)


def test_target_saturation_covers_coupled_rows_and_excludes_insert():
    phase = np.asarray([0, 0, 1, 2, 3, 4, 7])
    coupled = np.asarray([False, True, True, True, True, True, True])
    assert coupled_target_saturation_mask(
        phase,
        coupled,
        insert_phase=4,
    ).tolist() == [False, True, True, True, True, False, False]


def test_alignment_settle_requires_align_and_both_hands_inside_pose_error_gate():
    phase = np.asarray([3, 2, 3, 3])
    twist = np.zeros((4, TASK_DOF), dtype=np.float64)
    twist[0, 0] = ALIGN_SETTLE_LINEAR_ERROR_M - 1.0e-6
    twist[0, 9] = ALIGN_SETTLE_ANGULAR_ERROR_RAD - 1.0e-6
    twist[1] = twist[0]
    twist[2, 8] = ALIGN_SETTLE_LINEAR_ERROR_M
    twist[3, 11] = ALIGN_SETTLE_ANGULAR_ERROR_RAD
    assert alignment_settle_mask(
        phase, twist, align_phase=3
    ).tolist() == [True, False, False, False]


def test_settle_preference_stops_nullspace_without_mutating_inputs():
    jacobian, twist, current, preferred, limits = _problem(batch=2)
    preferred[:, 15] = 1.0
    original_preferred = preferred.copy()
    original_current = current.copy()
    mask = np.asarray([True, False])
    settling_preferred = suppress_settle_nullspace(preferred, current, mask)
    delta = _solve(
        jacobian,
        twist,
        current,
        settling_preferred,
        limits,
        nullspace_gain=0.1,
    )
    assert delta[0, 15] == 0.0
    assert delta[1, 15] == pytest.approx(0.1)
    assert np.array_equal(preferred, original_preferred)
    assert np.array_equal(current, original_current)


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


def test_insert_entry_waits_for_the_socket_to_reach_the_assembly_goal():
    from rby1_cable_assembly.height_controller import socket_at_assembly_goal

    goal = np.array([[0.55, 0.0, 1.02]])
    assert socket_at_assembly_goal(np.array([[0.55, 0.0, 1.0185]]), goal).tolist() == [True]
    # Run r1: both hands rising with the parts already aligned to each other.
    assert socket_at_assembly_goal(np.array([[0.5505, -0.0018, 0.92]]), goal).tolist() == [False]
    assert socket_at_assembly_goal(np.array([[0.55, 0.004, 1.02]]), goal).tolist() == [False]


def test_insert_entry_gate_accepts_tensors():
    torch = pytest.importorskip("torch")
    from rby1_cable_assembly.height_controller import socket_at_assembly_goal

    goal = torch.tensor([[0.55, 0.0, 1.02], [0.55, 0.0, 1.02]])
    socket = torch.tensor([[0.55, 0.0, 1.021], [0.55, 0.0, 0.92]])
    assert socket_at_assembly_goal(socket, goal).tolist() == [True, False]

