"""Coupled torso and arm control for height-varying RB-Y1 assembly cases.

The frozen RJ45 environment remains responsible for the collision-screened
initial arm clearance, phase transitions, grippers, contact evaluation, and
the INSERT control law.  After measured PREGRASP clearance, this module
replaces the joint target calculation through ALIGN with one 20-DoF solve and
bounds the source INSERT arm references before the source gravity bias.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

CONTROLLED_DOF = 20
TASK_DOF = 12
ARM_DOF = 7
TORSO_1_CONTROLLED_INDEX = 1
CLEARANCE_POSTURE_TOLERANCE_RAD = 0.003
ALIGN_SETTLE_LINEAR_ERROR_M = 0.002
ALIGN_SETTLE_ANGULAR_ERROR_RAD = 0.01
INSERT_ENTRY_SOCKET_TOLERANCE_M = 0.003
ALIGNMENT_INTEGRAL_GAIN = 0.25
INSERT_ARM_MAX_RAW_DELTA_RAD = 0.005
VERTICAL_LIFT_TRANSLATION_BOUND_M = 0.010
VERTICAL_LIFT_ROTATION_BOUND_RAD = 0.08
LEGACY_PREGRASP_KEYS = frozenset(
    {
        "torso_work_joint_positions_rad",
        "left_above_joint_positions_rad",
        "right_above_joint_positions_rad",
    }
)


@dataclass(frozen=True)
class CoupledControllerConfig:
    """Numerical limits for the height-case coupled DLS controller."""

    damping: float
    max_joint_delta_rad: float
    nullspace_gain: float = 0.05
    joint_limit_margin_rad: float = 1.0e-4
    preferred_joint_positions_rad: tuple[float, ...] | None = None
    workspace_torso_1_upper_rad: float | None = None
    align_preferred_joint_positions_rad: tuple[float, ...] | None = None
    preferred_error_limit_rad: float | None = None

    def __post_init__(self) -> None:
        values = (
            self.damping,
            self.max_joint_delta_rad,
            self.nullspace_gain,
            self.joint_limit_margin_rad,
        )
        if any(not isinstance(value, (int, float)) for value in values):
            raise TypeError("coupled controller limits must be numeric")
        if self.damping <= 0 or self.max_joint_delta_rad <= 0:
            raise ValueError("damping and max_joint_delta_rad must be positive")
        if self.nullspace_gain < 0 or self.joint_limit_margin_rad < 0:
            raise ValueError("nullspace gain and joint-limit margin must be non-negative")
        if (
            self.preferred_joint_positions_rad is not None
            and len(self.preferred_joint_positions_rad) != CONTROLLED_DOF
        ):
            raise ValueError("preferred posture must contain 20 joint positions")
        if (
            self.align_preferred_joint_positions_rad is not None
            and len(self.align_preferred_joint_positions_rad) != CONTROLLED_DOF
        ):
            raise ValueError("align preferred posture must contain 20 joint positions")
        if self.preferred_error_limit_rad is not None and self.preferred_error_limit_rad <= 0:
            raise ValueError("preferred error limit must be positive")
        if (
            self.workspace_torso_1_upper_rad is not None
            and (
                not isinstance(self.workspace_torso_1_upper_rad, (int, float))
                or not np.isfinite(self.workspace_torso_1_upper_rad)
            )
        ):
            raise ValueError("torso_1 workspace upper bound must be finite")


def controller_config(task_controller: dict[str, Any], fallback: Any) -> CoupledControllerConfig:
    """Read the additive height-controller block without accepting legacy gates."""

    if not isinstance(task_controller, dict):
        raise TypeError("task controller must be a mapping")
    present = sorted(LEGACY_PREGRASP_KEYS.intersection(task_controller))
    if present:
        raise ValueError(f"height controller rejects legacy pregrasp keys: {present}")
    block = task_controller.get("height_coupled_ik", {})
    if not isinstance(block, dict):
        raise TypeError("controller.height_coupled_ik must be a mapping")
    preferred = block.get("preferred_joint_positions_rad")
    if preferred is not None:
        preferred = tuple(float(value) for value in preferred)
    align_preferred = block.get("align_preferred_joint_positions_rad")
    if align_preferred is not None:
        align_preferred = tuple(float(value) for value in align_preferred)
    return CoupledControllerConfig(
        damping=float(block.get("damping", fallback.dls_damping)),
        max_joint_delta_rad=float(
            block.get("max_joint_delta_rad", fallback.max_joint_delta_rad)
        ),
        nullspace_gain=float(block.get("nullspace_gain", 0.05)),
        joint_limit_margin_rad=float(block.get("joint_limit_margin_rad", 1.0e-4)),
        preferred_joint_positions_rad=preferred,
        align_preferred_joint_positions_rad=align_preferred,
        preferred_error_limit_rad=(
            None
            if block.get("preferred_error_limit_rad") is None
            else float(block["preferred_error_limit_rad"])
        ),
        workspace_torso_1_upper_rad=(
            None
            if block.get("workspace_torso_1_upper_rad") is None
            else float(block["workspace_torso_1_upper_rad"])
        ),
    )


def limited_preferred_posture(preferred: Any, current: Any, limit: float | None):
    """Bound the posture pull so it cannot use up the shared joint step.

    The DLS step scales task and nullspace motion together. A far preferred
    posture would otherwise shrink the task motion to almost nothing.
    """

    if limit is None:
        return preferred
    return current + (preferred - current).clamp(-limit, limit)


def controlled_joint_ids(
    torso_joint_ids: Sequence[int],
    left_arm_joint_ids: Sequence[int],
    right_arm_joint_ids: Sequence[int],
) -> tuple[int, ...]:
    """Return the required 6 torso + 7 left + 7 right joint ordering."""

    groups = (tuple(torso_joint_ids), tuple(left_arm_joint_ids), tuple(right_arm_joint_ids))
    if tuple(map(len, groups)) != (6, 7, 7):
        raise ValueError("coupled controller requires 6 torso, 7 left-arm, and 7 right-arm joints")
    result = groups[0] + groups[1] + groups[2]
    if len(set(result)) != CONTROLLED_DOF or any(not isinstance(value, int) for value in result):
        raise ValueError("controlled joint IDs must be 20 unique integers")
    return result


def workspace_constrained_joint_limits(
    physical_limits: Any,
    torso_1_upper_rad: float | None,
):
    """Return controller-only limits with an optional torso_1 workspace cap."""

    if physical_limits.shape[-2:] != (CONTROLLED_DOF, 2):
        raise ValueError("workspace limits require B x 20 x 2 joint limits")
    result = (
        physical_limits.clone()
        if hasattr(physical_limits, "clone")
        else np.array(physical_limits, copy=True)
    )
    if torso_1_upper_rad is None:
        return result
    if not isinstance(torso_1_upper_rad, (int, float)) or not np.isfinite(
        torso_1_upper_rad
    ):
        raise ValueError("torso_1 workspace upper bound must be finite")
    if hasattr(result, "clamp"):
        effective_upper = result[..., TORSO_1_CONTROLLED_INDEX, 1].clamp(
            max=torso_1_upper_rad
        )
        invalid = effective_upper <= result[..., TORSO_1_CONTROLLED_INDEX, 0]
        if bool(invalid.any()):
            raise ValueError("torso_1 workspace upper bound leaves no valid range")
    else:
        effective_upper = np.minimum(
            result[..., TORSO_1_CONTROLLED_INDEX, 1], torso_1_upper_rad
        )
        if np.any(
            effective_upper <= result[..., TORSO_1_CONTROLLED_INDEX, 0]
        ):
            raise ValueError("torso_1 workspace upper bound leaves no valid range")
    result[..., TORSO_1_CONTROLLED_INDEX, 1] = effective_upper
    return result


def workspace_raw_reference_joint_limits(
    physical_limits: Any,
    torso_1_upper_rad: float | None,
    gravity_position_bias_rad: Any,
):
    """Intersect physical, gravity-shifted, and torso workspace raw ranges."""

    if gravity_position_bias_rad.shape != physical_limits.shape[:-1]:
        raise ValueError("gravity position bias must have shape B x 20")
    if hasattr(gravity_position_bias_rad, "clamp_min"):
        result = physical_limits.clone()
        positive_bias = gravity_position_bias_rad.clamp_min(0.0)
        negative_bias = (-gravity_position_bias_rad).clamp_min(0.0)
        result[..., 0] += negative_bias
        result[..., 1] -= positive_bias
        if bool((result[..., 0] >= result[..., 1]).any()):
            raise ValueError("gravity reservation leaves no physical joint range")
    else:
        bias_np = np.asarray(gravity_position_bias_rad)
        if not np.isfinite(bias_np).all():
            raise RuntimeError("gravity position bias must be finite")
        result = np.array(physical_limits, copy=True)
        positive_bias = np.maximum(bias_np, 0.0)
        result[..., 0] += np.maximum(-bias_np, 0.0)
        result[..., 1] -= positive_bias
        if np.any(result[..., 0] >= result[..., 1]):
            raise ValueError("gravity reservation leaves no physical joint range")
    if torso_1_upper_rad is not None:
        torso_positive_bias = positive_bias[..., TORSO_1_CONTROLLED_INDEX]
        workspace_upper = torso_1_upper_rad - torso_positive_bias
        if hasattr(result, "clamp"):
            reserved_upper = result[..., TORSO_1_CONTROLLED_INDEX, 1].minimum(
                workspace_upper
            )
            invalid = reserved_upper <= result[..., TORSO_1_CONTROLLED_INDEX, 0]
            if bool(invalid.any()):
                raise ValueError("gravity reservation leaves no torso_1 range")
        else:
            reserved_upper = np.minimum(
                result[..., TORSO_1_CONTROLLED_INDEX, 1], workspace_upper
            )
            if np.any(
                reserved_upper <= result[..., TORSO_1_CONTROLLED_INDEX, 0]
            ):
                raise ValueError("gravity reservation leaves no torso_1 range")
        result[..., TORSO_1_CONTROLLED_INDEX, 1] = reserved_upper
    return result


def workspace_applied_joint_targets(
    applied_targets: Any,
    torso_1_upper_rad: float | None,
):
    """Clamp the final applied torso_1 target without changing other joints."""

    if applied_targets.shape[-1] != CONTROLLED_DOF:
        raise ValueError("workspace applied targets require B x 20 joints")
    result = (
        applied_targets.clone()
        if hasattr(applied_targets, "clone")
        else np.array(applied_targets, copy=True)
    )
    if torso_1_upper_rad is None:
        return result
    if not isinstance(torso_1_upper_rad, (int, float)) or not np.isfinite(
        torso_1_upper_rad
    ):
        raise ValueError("torso_1 workspace upper bound must be finite")
    if hasattr(result, "clamp"):
        result[..., TORSO_1_CONTROLLED_INDEX] = result[
            ..., TORSO_1_CONTROLLED_INDEX
        ].clamp(max=torso_1_upper_rad)
    else:
        if not np.isfinite(result).all():
            raise RuntimeError("applied joint targets must be finite")
        result[..., TORSO_1_CONTROLLED_INDEX] = np.minimum(
            result[..., TORSO_1_CONTROLLED_INDEX], torso_1_upper_rad
        )
    return result


def initial_clearance_joint_positions(
    task_controller: dict[str, Any],
) -> tuple[float, ...]:
    """Return the frozen collision-screened arm posture used before Cartesian lift."""

    if not isinstance(task_controller, dict):
        raise TypeError("task controller must be a mapping")
    values = task_controller.get("initial_clearance_joint_positions_rad")
    if not isinstance(values, (list, tuple)) or len(values) != ARM_DOF:
        raise ValueError("initial clearance posture must contain seven arm joints")
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise TypeError("initial clearance posture must be numeric") from exc
    if not np.isfinite(result).all():
        raise ValueError("initial clearance posture must be finite")
    return result


def clearance_posture_mask(
    arm_positions: Any,
    target: Any,
    tolerance_rad: float,
):
    """Require both measured seven-joint arms to reach the clearance posture."""

    if not isinstance(tolerance_rad, (int, float)) or tolerance_rad <= 0:
        raise ValueError("clearance posture tolerance must be positive")
    if arm_positions.shape[-2:] != (2, ARM_DOF) or target.shape[-1:] != (ARM_DOF,):
        raise ValueError("clearance posture requires B x 2 x 7 arms and seven targets")
    error = arm_positions - target
    if hasattr(error, "abs"):
        return error.abs().amax(dim=(-2, -1)) <= tolerance_rad
    error_np = np.asarray(error)
    if not np.isfinite(error_np).all():
        raise RuntimeError("clearance posture measurements must be finite")
    return np.max(np.abs(error_np), axis=(-2, -1)) <= tolerance_rad


def bounded_posture_targets(
    current: Any,
    target: Any,
    *,
    max_joint_delta_rad: float,
):
    """Step measured arm positions toward the frozen posture without state writes."""

    if not isinstance(max_joint_delta_rad, (int, float)) or max_joint_delta_rad <= 0:
        raise ValueError("clearance posture step must be positive")
    if current.shape[-2:] != (2, ARM_DOF) or target.shape[-1:] != (ARM_DOF,):
        raise ValueError("clearance posture step requires B x 2 x 7 arms")
    delta = target - current
    if hasattr(delta, "clamp"):
        return current + delta.clamp(-max_joint_delta_rad, max_joint_delta_rad)
    delta_np = np.asarray(delta)
    if not np.isfinite(delta_np).all():
        raise RuntimeError("clearance posture step inputs must be finite")
    return np.asarray(current) + np.clip(
        delta_np, -max_joint_delta_rad, max_joint_delta_rad
    )


def coupled_control_mask(
    phase: Any,
    clearance_reached: Any,
    *,
    pregrasp_phase: int,
    align_phase: int,
):
    """Enable coupled IK only after measured PREGRASP clearance is reached."""

    active = phase <= align_phase
    waiting_for_clearance = (phase == pregrasp_phase) & ~clearance_reached
    return active & ~waiting_for_clearance


def vertical_lift_mask(
    phase: Any,
    clearance_reached: Any,
    lift_reached: Any,
    *,
    pregrasp_phase: int,
):
    """Select measured-clearance environments still below their safe wrist Z."""

    return (
        (phase == pregrasp_phase)
        & clearance_reached
        & ~lift_reached
    )


def vertical_only_twist(twist: Any, mask: Any):
    """Keep only world-Z translation for the two stacked hand twists."""

    if twist.ndim != 2 or twist.shape[1] != TASK_DOF:
        raise ValueError("vertical lift twist must have shape B x 12")
    if mask.shape != (twist.shape[0],):
        raise ValueError("vertical lift mask must have one value per environment")
    result = twist.clone() if hasattr(twist, "clone") else np.array(twist, copy=True)
    for offset in (0, 6):
        result[mask, offset : offset + 2] = 0.0
        result[mask, offset + 3 : offset + 6] = 0.0
    return result


def update_vertical_lift_pose_latch(
    position_latch: Any,
    quaternion_latch: Any,
    active: Any,
    current_positions: Any,
    current_quaternions: Any,
    enabled: Any,
):
    """Latch measured wrist poses once per vertical-lift gate entry."""

    batch = current_positions.shape[0]
    if current_positions.shape != (batch, 2, 3):
        raise ValueError("vertical lift positions must have shape B x 2 x 3")
    if position_latch.shape != current_positions.shape:
        raise ValueError("vertical lift position latch shape does not match")
    if current_quaternions.shape != (batch, 2, 4):
        raise ValueError("vertical lift quaternions must have shape B x 2 x 4")
    if quaternion_latch.shape != current_quaternions.shape:
        raise ValueError("vertical lift quaternion latch shape does not match")
    if active.shape != (batch,) or enabled.shape != (batch,):
        raise ValueError("vertical lift latch masks must have shape B")
    finite = (
        current_positions.isfinite().all()
        & current_quaternions.isfinite().all()
        if hasattr(current_positions, "isfinite")
        else np.isfinite(current_positions).all()
        and np.isfinite(current_quaternions).all()
    )
    if not bool(finite):
        raise RuntimeError("vertical lift pose latch inputs must be finite")

    next_positions = (
        position_latch.clone()
        if hasattr(position_latch, "clone")
        else np.array(position_latch, copy=True)
    )
    next_quaternions = (
        quaternion_latch.clone()
        if hasattr(quaternion_latch, "clone")
        else np.array(quaternion_latch, copy=True)
    )
    next_active = active.clone() if hasattr(active, "clone") else np.array(active, copy=True)
    entered = enabled & ~active
    next_positions[entered] = current_positions[entered]
    next_quaternions[entered] = current_quaternions[entered]
    next_active[~enabled] = False
    next_active[entered] = True
    return next_positions, next_quaternions, next_active, entered


def vertical_lift_pose_twist(
    twist: Any,
    mask: Any,
    current_positions: Any,
    target_positions: Any,
    rotation_errors: Any,
):
    """Close the vertical-lift loop around latched XY, quaternion, and safe Z."""

    batch = twist.shape[0] if twist.ndim == 2 else 0
    if twist.shape != (batch, TASK_DOF):
        raise ValueError("vertical lift twist must have shape B x 12")
    if mask.shape != (batch,):
        raise ValueError("vertical lift mask must have one value per environment")
    if current_positions.shape != (batch, 2, 3):
        raise ValueError("vertical lift current positions must have shape B x 2 x 3")
    if target_positions.shape != current_positions.shape:
        raise ValueError("vertical lift target positions must have shape B x 2 x 3")
    if rotation_errors.shape != (batch, 2, 3):
        raise ValueError("vertical lift rotation errors must have shape B x 2 x 3")
    result = twist.clone() if hasattr(twist, "clone") else np.array(twist, copy=True)
    position_error = target_positions - current_positions
    if hasattr(position_error, "clamp"):
        linear = position_error.clamp(
            -VERTICAL_LIFT_TRANSLATION_BOUND_M,
            VERTICAL_LIFT_TRANSLATION_BOUND_M,
        )
        angular = rotation_errors.clamp(
            -VERTICAL_LIFT_ROTATION_BOUND_RAD,
            VERTICAL_LIFT_ROTATION_BOUND_RAD,
        )
    else:
        linear = np.clip(
            position_error,
            -VERTICAL_LIFT_TRANSLATION_BOUND_M,
            VERTICAL_LIFT_TRANSLATION_BOUND_M,
        )
        angular = np.clip(
            rotation_errors,
            -VERTICAL_LIFT_ROTATION_BOUND_RAD,
            VERTICAL_LIFT_ROTATION_BOUND_RAD,
        )
    for hand, offset in enumerate((0, 6)):
        result[mask, offset : offset + 3] = linear[mask, hand]
        result[mask, offset + 3 : offset + 6] = angular[mask, hand]
    return result


def coupled_target_saturation_mask(
    phase: Any,
    coupled_control_active: Any,
    *,
    insert_phase: int,
):
    """Enable boundary-hold re-solving for every coupled pre-INSERT row."""

    if phase.shape != coupled_control_active.shape:
        raise ValueError("target saturation masks must have matching shapes")
    return coupled_control_active & (phase < insert_phase)


def alignment_settle_mask(
    phase: Any,
    twist: Any,
    *,
    align_phase: int,
):
    """Select ALIGN rows whose raw two-hand pose error is near assembly."""

    if twist.ndim != 2 or twist.shape[1] != TASK_DOF:
        raise ValueError("alignment settle twist must have shape B x 12")
    if phase.shape != (twist.shape[0],):
        raise ValueError("alignment settle phase must have one value per environment")
    if hasattr(twist, "abs"):
        linear = twist[:, [0, 1, 2, 6, 7, 8]].abs().amax(dim=1)
        angular = twist[:, [3, 4, 5, 9, 10, 11]].abs().amax(dim=1)
    else:
        twist_np = np.asarray(twist)
        linear = np.max(np.abs(twist_np[:, [0, 1, 2, 6, 7, 8]]), axis=1)
        angular = np.max(np.abs(twist_np[:, [3, 4, 5, 9, 10, 11]]), axis=1)
    return (
        (phase == align_phase)
        & (linear < ALIGN_SETTLE_LINEAR_ERROR_M)
        & (angular < ALIGN_SETTLE_ANGULAR_ERROR_RAD)
    )


def socket_at_assembly_goal(
    socket_position: Any,
    goal_position: Any,
    tolerance_m: float = INSERT_ENTRY_SOCKET_TOLERANCE_M,
):
    """Admit INSERT only at the goal.

    The source gate reads the plug relative to the socket, which is already true
    while both hands rise together toward the assembly height.
    """

    if hasattr(socket_position, "new_tensor"):
        return (socket_position - goal_position).norm(dim=-1) < tolerance_m
    offset = np.asarray(socket_position, dtype=np.float64) - np.asarray(goal_position, dtype=np.float64)
    return np.linalg.norm(offset, axis=-1) < tolerance_m


def suppress_settle_nullspace(preferred: Any, current: Any, mask: Any):
    """Use the measured posture as preference for selected settle rows."""

    if preferred.shape != current.shape or preferred.shape[-1] != CONTROLLED_DOF:
        raise ValueError("settle postures must have matching B x 20 shapes")
    if mask.shape != (current.shape[0],):
        raise ValueError("settle mask must have one value per environment")
    result = preferred.clone() if hasattr(preferred, "clone") else np.array(preferred, copy=True)
    result[mask] = current[mask]
    return result


def controller_state_snapshot(
    *,
    clearance_posture_reached: Any,
    pregrasp_lift_reached: Any,
    vertical_lift_active: Any,
    coupled_control_active: Any,
    controlled_joint_current: Any,
    controlled_joint_targets: Any,
    coupled_diagnostics: dict[str, Any] | None,
) -> dict[str, Any]:
    """Freeze measured controller telemetry without inventing uncomputed values."""

    def copied(value: Any) -> Any:
        if hasattr(value, "clone"):
            return value.clone()
        if isinstance(value, np.ndarray):
            return value.copy()
        return value

    diagnostics = coupled_diagnostics or {}
    return {
        "clearance_posture_reached": copied(clearance_posture_reached),
        "pregrasp_lift_reached": copied(pregrasp_lift_reached),
        "vertical_lift_active": copied(vertical_lift_active),
        "vertical_lift_pose_latch_active": copied(
            diagnostics.get("vertical_lift_pose_latch_active")
        ),
        "vertical_lift_pose_latch_entered": copied(
            diagnostics.get("vertical_lift_pose_latch_entered")
        ),
        "vertical_lift_target_positions_world_m": copied(
            diagnostics.get("vertical_lift_target_positions_world_m")
        ),
        "vertical_lift_target_quaternions_world_wxyz": copied(
            diagnostics.get("vertical_lift_target_quaternions_world_wxyz")
        ),
        "vertical_lift_target_saturation_active_set": copied(
            diagnostics.get("vertical_lift_target_saturation_active_set")
        ),
        "coupled_target_saturation_active_set": copied(
            diagnostics.get("coupled_target_saturation_active_set")
        ),
        "coupled_control_active": copied(coupled_control_active),
        "controlled_joint_current_rad": copied(controlled_joint_current),
        "controlled_joint_targets_rad": copied(controlled_joint_targets),
        "minimum_position_headroom_rad": copied(
            diagnostics.get("minimum_position_headroom_rad")
        ),
        "minimum_position_headroom_joint_index": copied(
            diagnostics.get("minimum_position_headroom_joint_index")
        ),
        "common_scale": copied(diagnostics.get("common_scale")),
        "jacobian_minimum_singular_value": copied(
            diagnostics.get("jacobian_minimum_singular_value")
        ),
        "joint_limit_recovery_active": copied(
            diagnostics.get("joint_limit_recovery_active")
        ),
        "outward_saturated_joint_count": copied(
            diagnostics.get("outward_saturated_joint_count")
        ),
        "target_saturated_joint_count": copied(
            diagnostics.get("target_saturated_joint_count")
        ),
        "joint_limit_active_set_iterations": copied(
            diagnostics.get("joint_limit_active_set_iterations")
        ),
        "near_alignment_nullspace_disabled": copied(
            diagnostics.get("near_alignment_nullspace_disabled")
        ),
        "alignment_integral_active": copied(
            diagnostics.get("alignment_integral_active")
        ),
        "alignment_integral_reinitialized": copied(
            diagnostics.get("alignment_integral_reinitialized")
        ),
        "alignment_integral_rebased_joint_count": copied(
            diagnostics.get("alignment_integral_rebased_joint_count")
        ),
        "alignment_integral_fixed_joint_count": copied(
            diagnostics.get("alignment_integral_fixed_joint_count")
        ),
        "alignment_integral_free_joint_count": copied(
            diagnostics.get("alignment_integral_free_joint_count")
        ),
        "alignment_integral_clamped_joint_count": copied(
            diagnostics.get("alignment_integral_clamped_joint_count")
        ),
        "alignment_integral_reference_rad": copied(
            diagnostics.get("alignment_integral_reference_rad")
        ),
        "insert_arm_raw_cap_active": copied(
            diagnostics.get("insert_arm_raw_cap_active")
        ),
        "insert_arm_pre_cap_max_abs_command_delta_rad": copied(
            diagnostics.get("insert_arm_pre_cap_max_abs_command_delta_rad")
        ),
        "insert_arm_command_clamped_joint_count": copied(
            diagnostics.get("insert_arm_command_clamped_joint_count")
        ),
        "insert_arm_reference_clamped_joint_count": copied(
            diagnostics.get("insert_arm_reference_clamped_joint_count")
        ),
        "insert_arm_minimum_position_headroom_rad": copied(
            diagnostics.get("insert_arm_minimum_position_headroom_rad")
        ),
        "insert_arm_gravity_position_bias_rad": copied(
            diagnostics.get("insert_arm_gravity_position_bias_rad")
        ),
        "insert_arm_position_headroom_rad": copied(
            diagnostics.get("insert_arm_position_headroom_rad")
        ),
        "insert_arm_joint_current_before_rad": copied(
            diagnostics.get("insert_arm_joint_current_before_rad")
        ),
        "insert_arm_raw_command_after_rad": copied(
            diagnostics.get("insert_arm_raw_command_after_rad")
        ),
        "insert_arm_stored_reference_after_rad": copied(
            diagnostics.get("insert_arm_stored_reference_after_rad")
        ),
        "insert_arm_raw_lower_rad": copied(
            diagnostics.get("insert_arm_raw_lower_rad")
        ),
        "insert_arm_raw_upper_rad": copied(
            diagnostics.get("insert_arm_raw_upper_rad")
        ),
    }


def controller_motion_snapshot(
    motion: dict[str, Any] | None,
    *,
    joint_current_after: Any,
    ee_position_after: Any,
    ee_rotation_delta: Any,
) -> dict[str, Any]:
    """Compare intended, Jacobian-predicted, and measured per-step motion."""

    fields = (
        "desired_twist",
        "commanded_joint_delta_rad",
        "predicted_task_delta_from_command",
        "gravity_torque_nm",
        "gravity_position_bias_rad",
        "measured_joint_delta_rad",
        "predicted_task_delta_from_measured_joint_delta",
        "actual_ee_position_delta_m",
        "actual_ee_rotation_delta_rad",
    )
    if motion is None:
        return {field: None for field in fields}

    def copied(value: Any) -> Any:
        if hasattr(value, "clone"):
            return value.clone()
        if isinstance(value, np.ndarray):
            return value.copy()
        return value

    jacobian = motion["jacobian"]
    commanded = motion["commanded_joint_delta"]
    measured = joint_current_after - motion["joint_current_before"]
    predicted_command = (jacobian @ commanded[..., None])[..., 0]
    predicted_measured = (jacobian @ measured[..., None])[..., 0]
    return {
        "desired_twist": copied(motion["desired_twist"]),
        "commanded_joint_delta_rad": copied(commanded),
        "predicted_task_delta_from_command": copied(predicted_command),
        "gravity_torque_nm": copied(motion["gravity_torque"]),
        "gravity_position_bias_rad": copied(motion["gravity_position_bias"]),
        "measured_joint_delta_rad": copied(measured),
        "predicted_task_delta_from_measured_joint_delta": copied(predicted_measured),
        "actual_ee_position_delta_m": copied(
            ee_position_after - motion["ee_position_before"]
        ),
        "actual_ee_rotation_delta_rad": copied(ee_rotation_delta),
    }


def bounded_joint_targets(
    current: Any,
    delta: Any,
    position_limits: Any,
    *,
    joint_limit_margin_rad: float = 0.0,
):
    """Clamp commanded targets without modifying measured joint positions."""

    if hasattr(current, "detach"):
        import torch

        lower = position_limits[:, :, 0] + joint_limit_margin_rad
        upper = position_limits[:, :, 1] - joint_limit_margin_rad
        return torch.maximum(
            torch.minimum(current + delta, upper),
            lower,
        )
    current_np = np.asarray(current)
    delta_np = np.asarray(delta)
    limits_np = np.asarray(position_limits)
    if current_np.shape != delta_np.shape or limits_np.shape != (*current_np.shape, 2):
        raise ValueError("bounded joint targets require B x J state and B x J x 2 limits")
    if not (
        np.isfinite(current_np).all()
        and np.isfinite(delta_np).all()
        and np.isfinite(limits_np).all()
    ):
        raise RuntimeError("bounded joint target inputs must be finite")
    lower = limits_np[:, :, 0] + joint_limit_margin_rad
    upper = limits_np[:, :, 1] - joint_limit_margin_rad
    if joint_limit_margin_rad < 0 or np.any(lower >= upper):
        raise ValueError("bounded joint target margin leaves no valid position range")
    return np.maximum(np.minimum(current_np + delta_np, upper), lower)


def bounded_persistent_joint_reference(
    *,
    reference: Any,
    active: Any,
    previous_fixed_mask: Any,
    current: Any,
    bounded_targets: Any,
    free_primary_delta: Any,
    fixed_mask: Any,
    enabled: Any,
    reset: Any,
    position_limits: Any,
    position_headroom: Any,
    gain: float,
    max_joint_delta_rad: float,
    joint_limit_margin_rad: float = 0.0,
):
    """Accumulate free-primary ALIGN demand inside drive and raw bounds.

    Entry and fixed/free transitions use the already bounded DLS target, so
    enabling the persistent reference cannot introduce a target jump.  Only
    continuing free joints integrate; fixed joints retain the active-set hold.
    """

    torch_input = hasattr(current, "detach")

    def as_numpy(value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    current_np = as_numpy(current)
    reference_np = as_numpy(reference)
    targets_np = as_numpy(bounded_targets)
    free_delta_np = as_numpy(free_primary_delta)
    limits_np = as_numpy(position_limits)
    headroom_np = as_numpy(position_headroom)
    fixed_np = as_numpy(fixed_mask).astype(bool, copy=False)
    previous_fixed_np = as_numpy(previous_fixed_mask).astype(bool, copy=False)
    active_np = as_numpy(active).astype(bool, copy=False)
    enabled_np = as_numpy(enabled).astype(bool, copy=False)
    reset_np = as_numpy(reset).astype(bool, copy=False)
    batch = current_np.shape[0] if current_np.ndim == 2 else 0
    expected = (batch, CONTROLLED_DOF)
    if batch == 0 or current_np.shape != expected:
        raise ValueError("persistent reference requires B x 20 current joints")
    for name, value in (
        ("reference", reference_np),
        ("bounded targets", targets_np),
        ("free primary delta", free_delta_np),
        ("fixed mask", fixed_np),
        ("previous fixed mask", previous_fixed_np),
        ("position headroom", headroom_np),
    ):
        if value.shape != expected:
            raise ValueError(f"persistent reference {name} must have shape B x 20")
    if limits_np.shape != (batch, CONTROLLED_DOF, 2):
        raise ValueError("persistent reference limits must have shape B x 20 x 2")
    for name, value in (("active", active_np), ("enabled", enabled_np), ("reset", reset_np)):
        if value.shape != (batch,):
            raise ValueError(f"persistent reference {name} must have shape B")
    numeric = (
        current_np,
        reference_np,
        targets_np,
        free_delta_np,
        limits_np,
        headroom_np,
    )
    if any(not np.isfinite(value).all() for value in numeric):
        raise RuntimeError("persistent reference inputs must be finite")
    if np.any(headroom_np < 0):
        raise RuntimeError("persistent reference headroom cannot be negative")
    if (
        not isinstance(gain, (int, float))
        or not np.isfinite(gain)
        or gain < 0
        or not isinstance(max_joint_delta_rad, (int, float))
        or not np.isfinite(max_joint_delta_rad)
        or max_joint_delta_rad <= 0
        or not isinstance(joint_limit_margin_rad, (int, float))
        or not np.isfinite(joint_limit_margin_rad)
        or joint_limit_margin_rad < 0
    ):
        raise ValueError("persistent reference gains and margins are invalid")

    lower = limits_np[:, :, 0] + joint_limit_margin_rad
    upper = limits_np[:, :, 1] - joint_limit_margin_rad
    if np.any(lower >= upper):
        raise ValueError("persistent reference margin leaves no valid joint range")
    motion_room = np.minimum(headroom_np, max_joint_delta_rad)
    lower = np.maximum(lower, current_np - motion_room)
    upper = np.minimum(upper, current_np + motion_room)
    invalid_window = lower > upper
    if np.any(invalid_window & enabled_np[:, None]):
        raise RuntimeError("persistent reference has no feasible drive window")

    entering = enabled_np & (~active_np | reset_np)
    continuing = enabled_np & active_np & ~reset_np
    changed = continuing[:, None] & (fixed_np != previous_fixed_np)
    integrating = continuing[:, None] & ~fixed_np & ~changed
    candidate = np.array(reference_np, copy=True)
    candidate[entering] = targets_np[entering]
    rebase = continuing[:, None] & (fixed_np | changed)
    candidate[rebase] = targets_np[rebase]
    candidate[integrating] += gain * free_delta_np[integrating]
    clipped = np.maximum(np.minimum(candidate, upper), lower)
    clamped = enabled_np[:, None] & ~np.isclose(
        clipped, candidate, rtol=0.0, atol=np.finfo(current_np.dtype).eps * 16.0
    )

    output = np.array(targets_np, copy=True)
    output[enabled_np] = clipped[enabled_np]
    next_reference = np.array(current_np, copy=True)
    next_reference[enabled_np] = clipped[enabled_np]
    next_active = np.array(enabled_np, copy=True)
    next_fixed = np.zeros_like(fixed_np)
    next_fixed[enabled_np] = fixed_np[enabled_np]
    diagnostics: dict[str, Any] = {
        "alignment_integral_active": next_active.copy(),
        "alignment_integral_reinitialized": entering.copy(),
        "alignment_integral_rebased_joint_count": np.count_nonzero(changed, axis=1),
        "alignment_integral_fixed_joint_count": np.count_nonzero(
            fixed_np & enabled_np[:, None], axis=1
        ),
        "alignment_integral_free_joint_count": np.count_nonzero(
            integrating, axis=1
        ),
        "alignment_integral_clamped_joint_count": np.count_nonzero(
            clamped, axis=1
        ),
        "alignment_integral_reference_rad": next_reference.copy(),
    }
    if not torch_input:
        return output, next_reference, next_active, next_fixed, diagnostics

    import torch

    def tensor(value: np.ndarray):
        if np.issubdtype(value.dtype, np.bool_):
            dtype = torch.bool
        elif np.issubdtype(value.dtype, np.integer):
            dtype = torch.long
        else:
            dtype = current.dtype
        return torch.as_tensor(value, device=current.device, dtype=dtype)

    tensor_diagnostics = {
        key: tensor(value) for key, value in diagnostics.items()
    }
    return (
        tensor(output),
        tensor(next_reference),
        tensor(next_active),
        tensor(next_fixed),
        tensor_diagnostics,
    )


def bounded_insert_arm_references(
    *,
    current: Any,
    command: Any,
    stored_reference: Any,
    physical_limits: Any,
    stiffness: Any,
    gravity: Any,
    effort_limits: Any,
    enabled: Any,
    max_joint_delta_rad: float = INSERT_ARM_MAX_RAW_DELTA_RAD,
):
    """Bound source INSERT commands and stored references independently."""

    torch_input = hasattr(current, "detach")

    def as_numpy(value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    current_np = as_numpy(current)
    command_np = as_numpy(command)
    reference_np = as_numpy(stored_reference)
    limits_np = as_numpy(physical_limits)
    stiffness_np = as_numpy(stiffness)
    gravity_np = as_numpy(gravity)
    effort_np = as_numpy(effort_limits)
    enabled_np = as_numpy(enabled).astype(bool, copy=False)
    batch = current_np.shape[0] if current_np.ndim == 2 else 0
    arm_dof = 2 * ARM_DOF
    expected = (batch, arm_dof)
    if batch == 0 or current_np.shape != expected:
        raise ValueError("INSERT arm bounds require B x 14 current joints")
    for name, value in (
        ("command", command_np),
        ("stored reference", reference_np),
        ("stiffness", stiffness_np),
        ("gravity", gravity_np),
        ("effort limits", effort_np),
    ):
        if value.shape != expected:
            raise ValueError(f"INSERT arm {name} must have shape B x 14")
    if limits_np.shape != (batch, arm_dof, 2):
        raise ValueError("INSERT arm limits must have shape B x 14 x 2")
    if enabled_np.shape != (batch,):
        raise ValueError("INSERT arm enabled mask must have shape B")
    numeric = (
        current_np,
        command_np,
        reference_np,
        limits_np,
        stiffness_np,
        gravity_np,
        effort_np,
    )
    if any(not np.isfinite(value).all() for value in numeric):
        raise RuntimeError("INSERT arm bound inputs must be finite")
    if np.any(stiffness_np <= 0) or np.any(effort_np <= 0):
        raise RuntimeError("INSERT arm bounds require positive drive limits")
    if (
        not isinstance(max_joint_delta_rad, (int, float))
        or not np.isfinite(max_joint_delta_rad)
        or max_joint_delta_rad <= 0
    ):
        raise ValueError("INSERT arm maximum joint delta must be positive")

    gravity_bias = gravity_np / stiffness_np
    raw_lower = limits_np[:, :, 0] + np.maximum(-gravity_bias, 0.0)
    raw_upper = limits_np[:, :, 1] - np.maximum(gravity_bias, 0.0)
    if np.any(raw_lower >= raw_upper):
        raise RuntimeError("INSERT gravity reservation leaves no arm range")
    headroom = np.maximum(effort_np - np.abs(gravity_np), 0.0) / stiffness_np
    headroom = np.minimum(headroom, max_joint_delta_rad)
    lower = np.maximum(raw_lower, current_np - headroom)
    upper = np.minimum(raw_upper, current_np + headroom)
    if np.any((lower > upper) & enabled_np[:, None]):
        raise RuntimeError("INSERT arm has no feasible raw target window")

    bounded_command = np.array(command_np, copy=True)
    bounded_reference = np.array(reference_np, copy=True)
    command_candidate = np.maximum(np.minimum(command_np, upper), lower)
    reference_candidate = np.maximum(np.minimum(reference_np, upper), lower)
    bounded_command[enabled_np] = command_candidate[enabled_np]
    bounded_reference[enabled_np] = reference_candidate[enabled_np]
    tolerance = np.finfo(current_np.dtype).eps * 16.0
    command_clamped = enabled_np[:, None] & ~np.isclose(
        bounded_command, command_np, rtol=0.0, atol=tolerance
    )
    reference_clamped = enabled_np[:, None] & ~np.isclose(
        bounded_reference, reference_np, rtol=0.0, atol=tolerance
    )
    pre_cap_delta = np.max(np.abs(command_np - current_np), axis=1)
    diagnostics: dict[str, Any] = {
        "insert_arm_raw_cap_active": enabled_np.copy(),
        "insert_arm_pre_cap_max_abs_command_delta_rad": np.where(
            enabled_np, pre_cap_delta, 0.0
        ),
        "insert_arm_command_clamped_joint_count": np.count_nonzero(
            command_clamped, axis=1
        ),
        "insert_arm_reference_clamped_joint_count": np.count_nonzero(
            reference_clamped, axis=1
        ),
        "insert_arm_minimum_position_headroom_rad": np.where(
            enabled_np, np.min(headroom, axis=1), 0.0
        ),
        "insert_arm_gravity_position_bias_rad": gravity_bias.copy(),
        "insert_arm_position_headroom_rad": headroom.copy(),
        "insert_arm_joint_current_before_rad": current_np.copy(),
        "insert_arm_raw_command_after_rad": bounded_command.copy(),
        "insert_arm_stored_reference_after_rad": bounded_reference.copy(),
        "insert_arm_raw_lower_rad": raw_lower.copy(),
        "insert_arm_raw_upper_rad": raw_upper.copy(),
    }
    if not torch_input:
        return bounded_command, bounded_reference, diagnostics

    import torch

    def tensor(value: np.ndarray):
        if np.issubdtype(value.dtype, np.bool_):
            dtype = torch.bool
        elif np.issubdtype(value.dtype, np.integer):
            dtype = torch.long
        else:
            dtype = current.dtype
        return torch.as_tensor(value, device=current.device, dtype=dtype)

    return (
        tensor(bounded_command),
        tensor(bounded_reference),
        {key: tensor(value) for key, value in diagnostics.items()},
    )


def stack_bimanual_jacobian(
    jacobians: Any,
    left_ee_jacobian_id: int,
    right_ee_jacobian_id: int,
    joint_ids: Sequence[int],
):
    """Stack both measured PhysX end-effector Jacobians as ``B x 12 x 20``."""

    joint_ids = tuple(joint_ids)
    if len(joint_ids) != CONTROLLED_DOF:
        raise ValueError("stacked Jacobian requires exactly 20 controlled joints")
    if jacobians.ndim != 4 or jacobians.shape[2] != 6:
        raise ValueError("PhysX Jacobians must have shape B x bodies x 6 x joints")
    finite = (
        jacobians.isfinite().all()
        if hasattr(jacobians, "isfinite")
        else np.isfinite(jacobians).all()
    )
    if not bool(finite):
        raise RuntimeError("PhysX Jacobians contain non-finite values")
    if hasattr(jacobians, "detach"):
        import torch

        left = jacobians[:, left_ee_jacobian_id, :, joint_ids]
        right = jacobians[:, right_ee_jacobian_id, :, joint_ids]
        result = torch.cat((left, right), dim=1)
    else:
        left = np.take(jacobians[:, left_ee_jacobian_id], joint_ids, axis=2)
        right = np.take(jacobians[:, right_ee_jacobian_id], joint_ids, axis=2)
        result = np.concatenate((left, right), axis=1)
    if result.shape[1:] != (TASK_DOF, CONTROLLED_DOF):
        raise RuntimeError(f"unexpected coupled Jacobian shape: {tuple(result.shape)}")
    return result


def coupled_dls_step(
    jacobian: Any,
    twist: Any,
    current: Any,
    preferred: Any,
    position_limits: Any,
    *,
    damping: float,
    max_joint_delta_rad: float,
    nullspace_gain: float,
    joint_limit_margin_rad: float,
    position_headroom: Any | None = None,
    target_saturation_active: Any | None = None,
    return_diagnostics: bool = False,
):
    """Solve coupled DLS with reduced-J active sets and bounded free scaling.

    Joints whose candidate motion points out of a saturated limit are removed
    monotonically.  The primary and exact-nullspace terms are then recomputed
    on the remaining Jacobian columns before step and effort scaling.  An
    opt-in target-saturation mode holds position-bound joints at their safe
    boundary and rescales only the remaining free-joint direction.
    """

    torch_input = hasattr(current, "detach")

    def as_numpy(value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    jacobian_np = as_numpy(jacobian)
    twist_np = as_numpy(twist)
    current_np = as_numpy(current)
    preferred_np = as_numpy(preferred)
    position_limits_np = as_numpy(position_limits)
    headroom_np = None if position_headroom is None else as_numpy(position_headroom)
    if jacobian_np.ndim != 3 or jacobian_np.shape[1:] != (TASK_DOF, CONTROLLED_DOF):
        raise ValueError("jacobian must have shape B x 12 x 20")
    batch = jacobian_np.shape[0]
    if target_saturation_active is None:
        target_saturation_np = np.zeros(batch, dtype=bool)
    else:
        target_saturation_np = as_numpy(target_saturation_active)
        if target_saturation_np.ndim == 0:
            target_saturation_np = np.full(
                batch, bool(target_saturation_np), dtype=bool
            )
        if target_saturation_np.shape != (batch,):
            raise ValueError("target saturation mode must have one value per environment")
        target_saturation_np = target_saturation_np.astype(bool, copy=False)
    expected = (batch, CONTROLLED_DOF)
    if twist_np.shape != (batch, TASK_DOF):
        raise ValueError("twist must have shape B x 12")
    if current_np.shape != expected or preferred_np.shape != expected:
        raise ValueError("current and preferred postures must have shape B x 20")
    if position_limits_np.shape != (batch, CONTROLLED_DOF, 2):
        raise ValueError("position_limits must have shape B x 20 x 2")
    values = (jacobian_np, twist_np, current_np, preferred_np, position_limits_np)
    if headroom_np is not None:
        if headroom_np.shape != expected:
            raise ValueError("position_headroom must have shape B x 20")
        if np.any(headroom_np < 0):
            raise RuntimeError("position headroom cannot be negative")
        values += (headroom_np,)
    if any(not np.isfinite(value).all() for value in values):
        raise RuntimeError("coupled DLS inputs must be finite")
    if damping <= 0 or max_joint_delta_rad <= 0 or nullspace_gain < 0:
        raise ValueError("invalid coupled DLS gains")

    lower, upper = position_limits_np[:, :, 0], position_limits_np[:, :, 1]
    if np.any(lower >= upper):
        raise RuntimeError("current posture joint-limit ordering is invalid")
    overshoot = np.maximum(
        np.maximum(lower - current_np, current_np - upper),
        0.0,
    )
    overshoot_epsilon = np.finfo(current_np.dtype).eps * 16.0
    if np.any(overshoot > max_joint_delta_rad + overshoot_epsilon):
        raise RuntimeError(
            "current posture joint-limit overshoot exceeds one controller step"
        )
    recovery_active = np.any(overshoot > overshoot_epsilon, axis=1)

    lower_safe = lower + joint_limit_margin_rad
    upper_safe = upper - joint_limit_margin_rad
    if np.any(lower_safe >= upper_safe):
        raise ValueError("joint-limit margin leaves no valid position range")
    task_identity = np.eye(TASK_DOF, dtype=jacobian_np.dtype)
    singular_values = np.linalg.svd(jacobian_np, compute_uv=False)
    unscaled = np.zeros_like(current_np)
    fixed_deltas = np.zeros_like(current_np)
    fixed_masks = np.zeros_like(current_np, dtype=bool)
    outward_saturated = np.zeros_like(current_np, dtype=bool)
    target_saturated = np.zeros_like(current_np, dtype=bool)
    active_set_iterations = np.zeros(batch, dtype=np.int64)

    def reduced_candidate(
        env_index: int,
        fixed: np.ndarray,
    ) -> np.ndarray:
        candidate = np.zeros(CONTROLLED_DOF, dtype=current_np.dtype)
        free = np.flatnonzero(~fixed)
        if free.size == 0:
            return candidate
        reduced_jacobian = jacobian_np[env_index][:, free]
        # A boundary hold is a position-drive demand, not observed motion.
        # Treat held joints as stationary until measured state says otherwise;
        # subtracting J @ (boundary - current) creates a phantom task step when
        # gravity or payload keeps the joint below its commanded boundary.
        residual_twist = twist_np[env_index]
        lhs = (
            reduced_jacobian @ reduced_jacobian.T
            + damping**2 * task_identity
        )
        damped_inverse = reduced_jacobian.T @ np.linalg.solve(lhs, task_identity)
        primary = damped_inverse @ residual_twist
        left_vectors, reduced_singular_values, right_vectors_t = np.linalg.svd(
            reduced_jacobian, full_matrices=False
        )
        singular_tolerance = (
            np.finfo(jacobian_np.dtype).eps
            * max(TASK_DOF, free.size)
            * reduced_singular_values[:1]
        )
        inverse_singular_values = np.divide(
            1.0,
            reduced_singular_values,
            out=np.zeros_like(reduced_singular_values),
            where=reduced_singular_values > singular_tolerance,
        )
        exact_inverse = right_vectors_t.T @ (
            inverse_singular_values[:, None] * left_vectors.T
        )
        projector = (
            np.eye(free.size, dtype=jacobian_np.dtype)
            - exact_inverse @ reduced_jacobian
        )
        posture_error = preferred_np[env_index, free] - current_np[env_index, free]
        candidate[free] = primary + projector @ (nullspace_gain * posture_error)
        return candidate

    for env_index in range(batch):
        fixed = np.zeros(CONTROLLED_DOF, dtype=bool)
        fixed_delta = np.zeros(CONTROLLED_DOF, dtype=current_np.dtype)
        motion_cap = np.full(CONTROLLED_DOF, max_joint_delta_rad, dtype=current_np.dtype)
        if headroom_np is not None:
            motion_cap = np.minimum(motion_cap, headroom_np[env_index])
        for _ in range(CONTROLLED_DOF):
            candidate = reduced_candidate(env_index, fixed)
            outward = (
                (candidate < 0)
                & (current_np[env_index] <= lower_safe[env_index])
            ) | (
                (candidate > 0)
                & (current_np[env_index] >= upper_safe[env_index])
            )
            newly_outward = outward & ~fixed
            if np.any(newly_outward):
                fixed |= newly_outward
                outward_saturated[env_index] |= newly_outward
                active_set_iterations[env_index] += 1
                continue

            if target_saturation_np[env_index]:
                positive_room = np.maximum(
                    upper_safe[env_index] - current_np[env_index], 0.0
                )
                negative_room = np.maximum(
                    current_np[env_index] - lower_safe[env_index], 0.0
                )
                directional_room = np.where(
                    candidate >= 0, positive_room, negative_room
                )
                allowed = np.minimum(motion_cap, directional_room)
                magnitude = np.abs(candidate)
                epsilon = np.finfo(candidate.dtype).eps
                ratio = np.divide(
                    allowed,
                    np.maximum(magnitude, epsilon),
                    out=np.full_like(allowed, np.inf),
                    where=(~fixed) & (magnitude > epsilon),
                )
                free_ratio = ratio[~fixed]
                limiting_ratio = min(
                    1.0,
                    float(np.min(free_ratio)) if free_ratio.size else 1.0,
                )
                ratio_tolerance = max(epsilon * 64.0, 1.0e-9)
                position_limited = directional_room <= (
                    motion_cap + ratio_tolerance
                )
                newly_target_saturated = (
                    ~fixed
                    & position_limited
                    & (magnitude > epsilon)
                    & (ratio <= limiting_ratio + ratio_tolerance)
                    & (limiting_ratio < 1.0)
                )
                if np.any(newly_target_saturated):
                    boundary_delta = np.copysign(
                        directional_room, candidate
                    )
                    fixed_delta[newly_target_saturated] = boundary_delta[
                        newly_target_saturated
                    ]
                    fixed |= newly_target_saturated
                    target_saturated[env_index] |= newly_target_saturated
                    active_set_iterations[env_index] += 1
                    continue

            unscaled[env_index] = candidate
            break
        else:
            if not np.all(fixed):
                raise RuntimeError("joint-limit active set did not converge")
            unscaled[env_index] = 0.0
        fixed_deltas[env_index] = fixed_delta
        fixed_masks[env_index] = fixed

    constrained = unscaled
    positive_room = np.maximum(upper_safe - current_np, 0.0)
    negative_room = np.maximum(current_np - lower_safe, 0.0)
    directional_room = np.where(constrained >= 0, positive_room, negative_room)
    allowed = np.minimum(np.full_like(constrained, max_joint_delta_rad), directional_room)
    if headroom_np is not None:
        allowed = np.minimum(allowed, headroom_np)
    magnitude = np.abs(constrained)
    epsilon = np.finfo(constrained.dtype).eps
    ratio = np.divide(
        allowed,
        np.maximum(magnitude, epsilon),
        out=np.full_like(allowed, np.inf),
        where=magnitude > epsilon,
    )
    ratio[fixed_masks] = np.inf
    scale = np.minimum(
        np.ones((batch, 1), dtype=unscaled.dtype),
        np.min(ratio, axis=1, keepdims=True),
    )
    scaled_free_delta = constrained * scale
    delta_np = fixed_deltas + scaled_free_delta
    if not np.isfinite(delta_np).all():
        raise RuntimeError("coupled DLS produced a non-finite joint step")
    diagnostics = {
        "minimum_position_headroom_rad": (
            None if headroom_np is None else np.min(headroom_np, axis=1)
        ),
        "minimum_position_headroom_joint_index": (
            None if headroom_np is None else np.argmin(headroom_np, axis=1)
        ),
        "common_scale": scale[:, 0].copy(),
        "jacobian_minimum_singular_value": singular_values[:, -1].copy(),
        "joint_limit_recovery_active": recovery_active,
        "outward_saturated_joint_count": np.count_nonzero(
            outward_saturated, axis=1
        ),
        "target_saturated_joint_count": np.count_nonzero(
            target_saturated, axis=1
        ),
        "joint_limit_active_set_iterations": active_set_iterations,
        "fixed_joint_mask": fixed_masks.copy(),
        "scaled_free_joint_delta_rad": scaled_free_delta.copy(),
    }
    if torch_input:
        import torch

        delta = torch.as_tensor(delta_np, device=current.device, dtype=current.dtype)
    else:
        delta = delta_np
    if return_diagnostics:
        return delta, diagnostics
    return delta


def make_height_controller_env_type(base_cls: type) -> type:
    """Wrap a configured frozen RJ45 environment with the coupled controller."""

    if not isinstance(base_cls, type):
        raise TypeError("base_cls must be an environment type")

    import torch
    from isaaclab.utils.math import quat_apply, quat_box_minus
    from rby1_assembly.isaac_env import GRASP_CENTER_IN_WRIST_M, AssemblyPhase

    class HeightCoupledControllerEnv(base_cls):
        def __init__(self, cfg, render_mode=None, **kwargs):
            self._height_controller_config = controller_config(
                cfg.rj45_task["controller"], cfg
            )
            self._height_initial_clearance = initial_clearance_joint_positions(
                cfg.rj45_task["controller"]
            )
            super().__init__(cfg, render_mode, **kwargs)
            if not hasattr(self, "_hand_contact_sensors"):
                raise RuntimeError(
                    "height controller requires the passive cross-hand collision monitor"
                )
            self._height_controlled_joint_ids = controlled_joint_ids(
                self._torso_joint_ids,
                self._left_arm_joint_ids,
                self._right_arm_joint_ids,
            )
            torso_1_ids, torso_1_names = self.robot.find_joints(
                "torso_1", preserve_order=True
            )
            if (
                torso_1_names != ["torso_1"]
                or torso_1_ids != [
                    self._height_controlled_joint_ids[TORSO_1_CONTROLLED_INDEX]
                ]
            ):
                raise RuntimeError("controlled joint index 1 must be exactly torso_1")
            self._height_preferred_posture = None
            self._height_clearance_posture_reached = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            self._height_last_coupled_active = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            self._height_last_vertical_lift_active = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            self._height_last_coupled_diagnostics = None
            self._height_last_insert_cap_diagnostics = None
            self._height_last_motion_diagnostics = None
            ee_body_ids = [self._left_ee_body_id, self._right_ee_body_id]
            self._height_vertical_lift_target_positions = (
                self.robot.data.body_pos_w[:, ee_body_ids].detach().clone()
            )
            self._height_vertical_lift_target_quaternions = (
                self.robot.data.body_quat_w[:, ee_body_ids].detach().clone()
            )
            self._height_vertical_lift_pose_active = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            self._height_vertical_lift_pose_entered = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            controlled_current = self.robot.data.joint_pos[
                :, self._height_controlled_joint_ids
            ]
            self._height_alignment_integral_reference = (
                controlled_current.detach().clone()
            )
            self._height_alignment_integral_active = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            self._height_alignment_integral_fixed_mask = torch.zeros(
                (self.num_envs, CONTROLLED_DOF),
                dtype=torch.bool,
                device=self.device,
            )
            self._height_alignment_integral_retry_count = self._retry_count.clone()
            self._height_last_alignment_integral_diagnostics = None

        def _clear_height_alignment_integral(self, env_selector=None) -> None:
            if env_selector is None:
                env_selector = self.robot._ALL_INDICES
            joint_ids = self._height_controlled_joint_ids
            current = self.robot.data.joint_pos[:, joint_ids]
            self._height_alignment_integral_reference[env_selector] = current[
                env_selector
            ]
            self._height_alignment_integral_active[env_selector] = False
            self._height_alignment_integral_fixed_mask[env_selector] = False

        def _transition_where(self, mask, phase, now, *args, **kwargs):
            if phase == AssemblyPhase.INSERT:
                goal = self.scene.env_origins + torch.tensor(
                    self.cfg.assembly_socket_goal_m,
                    device=self.device,
                    dtype=self.scene.env_origins.dtype,
                )
                mask = mask & socket_at_assembly_goal(self.socket.data.root_pos_w, goal)
            super()._transition_where(mask, phase, now, *args, **kwargs)

        def _preferred_posture(self, current):
            configured = self._height_controller_config.preferred_joint_positions_rad
            if configured is not None:
                preferred = torch.tensor(
                    configured, device=self.device, dtype=current.dtype
                ).expand_as(current)
                carrying = self._height_controller_config.align_preferred_joint_positions_rad
                if carrying is not None:
                    # Grasp and assembly postures differ a lot; one target would fight the other.
                    preferred = torch.where(
                        (self._phase >= int(AssemblyPhase.ALIGN)).unsqueeze(-1),
                        torch.tensor(carrying, device=self.device, dtype=current.dtype).expand_as(current),
                        preferred,
                    )
                # The approach needs the full pull so the torso leans before the arms
                # straighten; once parts are held, task motion must come first.
                limited = limited_preferred_posture(
                    preferred, current, self._height_controller_config.preferred_error_limit_rad
                )
                return torch.where(
                    (self._phase >= int(AssemblyPhase.CHECK_LIFT)).unsqueeze(-1), limited, preferred
                )
            if self._height_preferred_posture is None:
                self._height_preferred_posture = current.detach().clone()
            return self._height_preferred_posture

        def _height_safe_wrist_z(self):
            left_grasp, left_quat, right_grasp, right_quat = self._grasp_target_poses()
            offset = torch.tensor(
                GRASP_CENTER_IN_WRIST_M,
                device=self.device,
                dtype=left_grasp.dtype,
            ).expand(self.num_envs, -1)
            left_wrist = left_grasp - quat_apply(left_quat, offset)
            right_wrist = right_grasp - quat_apply(right_quat, offset)
            clearance = float(self.cfg.pregrasp_above_height_m)
            return left_wrist[:, 2] + clearance, right_wrist[:, 2] + clearance

        def _pregrasp_lift_targets(self, left_ee, right_ee):
            left_target, right_target = left_ee.clone(), right_ee.clone()
            left_safe_z, right_safe_z = self._height_safe_wrist_z()
            left_target[:, 2] = torch.maximum(left_ee[:, 2], left_safe_z)
            right_target[:, 2] = torch.maximum(right_ee[:, 2], right_safe_z)
            if hasattr(self, "_height_vertical_lift_pose_active"):
                active = self._height_vertical_lift_pose_active
                left_target[active] = self._height_vertical_lift_target_positions[
                    active, 0
                ]
                right_target[active] = self._height_vertical_lift_target_positions[
                    active, 1
                ]
                left_target[active, 2] = left_safe_z[active]
                right_target[active, 2] = right_safe_z[active]
            return left_target, right_target

        def _update_height_vertical_lift_pose(self, lifting_vertically) -> None:
            ee_body_ids = [self._left_ee_body_id, self._right_ee_body_id]
            (
                self._height_vertical_lift_target_positions,
                self._height_vertical_lift_target_quaternions,
                self._height_vertical_lift_pose_active,
                self._height_vertical_lift_pose_entered,
            ) = update_vertical_lift_pose_latch(
                self._height_vertical_lift_target_positions,
                self._height_vertical_lift_target_quaternions,
                self._height_vertical_lift_pose_active,
                self.robot.data.body_pos_w[:, ee_body_ids],
                self.robot.data.body_quat_w[:, ee_body_ids],
                lifting_vertically,
            )

        def _pregrasp_lift_mask(self, left_ee, right_ee):
            left_safe_z, right_safe_z = self._height_safe_wrist_z()
            return (left_ee[:, 2] >= left_safe_z - 0.005) & (
                right_ee[:, 2] >= right_safe_z - 0.005
            )

        def _pregrasp_clearance_joint_targets(self):
            return torch.tensor(
                self._height_initial_clearance,
                device=self.device,
                dtype=self.robot.data.joint_pos.dtype,
            ).expand(self.num_envs, -1)

        def _bound_insert_arm_targets(self, insertion) -> None:
            if not torch.any(insertion):
                self._height_last_insert_cap_diagnostics = None
                return
            joint_ids = self._arm_joint_ids
            current = self.robot.data.joint_pos[:, joint_ids]
            bounded_command, bounded_reference, diagnostics = (
                bounded_insert_arm_references(
                    current=current,
                    command=self._joint_targets[:, joint_ids],
                    stored_reference=self._insert_joint_targets,
                    physical_limits=self.robot.data.soft_joint_pos_limits[
                        :, joint_ids
                    ],
                    stiffness=self.robot.data.joint_stiffness[:, joint_ids],
                    gravity=self.robot.root_physx_view.get_gravity_compensation_forces()[
                        :, joint_ids
                    ],
                    effort_limits=self.robot.data.joint_effort_limits[:, joint_ids],
                    enabled=insertion,
                )
            )
            command = self._joint_targets[:, joint_ids]
            command[insertion] = bounded_command[insertion]
            self._joint_targets[:, joint_ids] = command
            self._insert_joint_targets[insertion] = bounded_reference[insertion]
            self._height_last_insert_cap_diagnostics = diagnostics

        def _pre_physics_step(self, actions) -> None:
            active_before = self._phase <= int(AssemblyPhase.ALIGN)
            if torch.any(active_before) and torch.any(actions[active_before].abs() > 1.0e-9):
                raise ValueError(
                    "height coupled controller accepts zero residual actions before INSERT"
                )
            super()._pre_physics_step(actions)
            self._bound_insert_arm_targets(
                self._phase == int(AssemblyPhase.INSERT)
            )
            retry_changed = (
                self._retry_count != self._height_alignment_integral_retry_count
            )
            self._height_alignment_integral_retry_count[:] = self._retry_count
            clearance_target = torch.tensor(
                self._height_initial_clearance,
                device=self.device,
                dtype=self.robot.data.joint_pos.dtype,
            )
            measured_arms = torch.stack(
                (
                    self.robot.data.joint_pos[:, self._left_arm_joint_ids],
                    self.robot.data.joint_pos[:, self._right_arm_joint_ids],
                ),
                dim=1,
            )
            in_pregrasp = self._phase == int(AssemblyPhase.PREGRASP)
            reached_now = clearance_posture_mask(
                measured_arms,
                clearance_target,
                CLEARANCE_POSTURE_TOLERANCE_RAD,
            )
            self._height_clearance_posture_reached |= in_pregrasp & reached_now
            waiting_for_clearance = (
                in_pregrasp & ~self._height_clearance_posture_reached
            )
            if torch.any(waiting_for_clearance):
                clearance_targets = bounded_posture_targets(
                    measured_arms,
                    clearance_target,
                    max_joint_delta_rad=self.cfg.max_joint_delta_rad,
                )
                for arm_index, joint_ids in enumerate(
                    (self._left_arm_joint_ids, self._right_arm_joint_ids)
                ):
                    selected = self._joint_targets[:, joint_ids]
                    selected[waiting_for_clearance] = clearance_targets[
                        waiting_for_clearance, arm_index
                    ]
                    self._joint_targets[:, joint_ids] = selected
            active = coupled_control_mask(
                self._phase,
                self._height_clearance_posture_reached,
                pregrasp_phase=int(AssemblyPhase.PREGRASP),
                align_phase=int(AssemblyPhase.ALIGN),
            )
            lifting_vertically = vertical_lift_mask(
                self._phase,
                self._height_clearance_posture_reached,
                self._pregrasp_lift_reached,
                pregrasp_phase=int(AssemblyPhase.PREGRASP),
            )
            self._height_last_coupled_active = active.clone()
            self._height_last_vertical_lift_active = lifting_vertically.clone()
            self._update_height_vertical_lift_pose(lifting_vertically)
            if not torch.any(active):
                self._clear_height_alignment_integral()
                self._height_last_coupled_diagnostics = None
                self._height_last_motion_diagnostics = None
                self._height_last_alignment_integral_diagnostics = None
                return

            left_twist, right_twist = self._desired_ee_twists()
            twist = torch.cat((left_twist, right_twist), dim=1)
            ee_body_ids = [self._left_ee_body_id, self._right_ee_body_id]
            ee_positions = self.robot.data.body_pos_w[:, ee_body_ids]
            ee_quaternions = self.robot.data.body_quat_w[:, ee_body_ids]
            left_lift_target, right_lift_target = self._pregrasp_lift_targets(
                ee_positions[:, 0], ee_positions[:, 1]
            )
            lift_target_positions = torch.stack(
                (left_lift_target, right_lift_target), dim=1
            )
            lift_rotation_errors = quat_box_minus(
                self._height_vertical_lift_target_quaternions.reshape(-1, 4),
                ee_quaternions.reshape(-1, 4),
            ).reshape(self.num_envs, 2, 3)
            twist = vertical_lift_pose_twist(
                twist,
                lifting_vertically,
                ee_positions,
                lift_target_positions,
                lift_rotation_errors,
            )
            settling_alignment = alignment_settle_mask(
                self._phase,
                twist,
                align_phase=int(AssemblyPhase.ALIGN),
            )
            joint_ids = self._height_controlled_joint_ids
            jacobian = stack_bimanual_jacobian(
                self.robot.root_physx_view.get_jacobians(),
                self._left_ee_jacobian_id,
                self._right_ee_jacobian_id,
                joint_ids,
            )
            current = self.robot.data.joint_pos[:, joint_ids]
            physical_limits = self.robot.data.soft_joint_pos_limits[:, joint_ids]
            stiffness = self.robot.data.joint_stiffness[:, joint_ids]
            effort_limits = self.robot.data.joint_effort_limits[:, joint_ids]
            gravity = self.robot.root_physx_view.get_gravity_compensation_forces()[:, joint_ids]
            if (
                not torch.isfinite(stiffness).all()
                or not torch.isfinite(effort_limits).all()
                or not torch.isfinite(gravity).all()
                or torch.any(stiffness <= 0)
                or torch.any(effort_limits <= 0)
            ):
                raise RuntimeError("coupled control requires finite positive drive limits")
            config = self._height_controller_config
            gravity_position_bias = gravity / stiffness
            limits = workspace_raw_reference_joint_limits(
                physical_limits,
                config.workspace_torso_1_upper_rad,
                gravity_position_bias,
            )
            headroom = ((effort_limits - gravity.abs()).clamp_min(0.0) / stiffness).clamp(
                max=config.max_joint_delta_rad
            )
            delta, diagnostics = coupled_dls_step(
                jacobian,
                twist,
                current,
                suppress_settle_nullspace(
                    self._preferred_posture(current),
                    current,
                    settling_alignment,
                ),
                limits,
                damping=config.damping,
                max_joint_delta_rad=config.max_joint_delta_rad,
                nullspace_gain=config.nullspace_gain,
                joint_limit_margin_rad=config.joint_limit_margin_rad,
                position_headroom=headroom,
                target_saturation_active=coupled_target_saturation_mask(
                    self._phase,
                    active,
                    insert_phase=int(AssemblyPhase.INSERT),
                ),
                return_diagnostics=True,
            )
            diagnostics["vertical_lift_pose_latch_active"] = (
                self._height_vertical_lift_pose_active.clone()
            )
            diagnostics["vertical_lift_pose_latch_entered"] = (
                self._height_vertical_lift_pose_entered.clone()
            )
            diagnostics["vertical_lift_target_positions_world_m"] = (
                lift_target_positions.clone()
            )
            diagnostics["vertical_lift_target_quaternions_world_wxyz"] = (
                self._height_vertical_lift_target_quaternions.clone()
            )
            diagnostics["vertical_lift_target_saturation_active_set"] = (
                lifting_vertically.clone()
            )
            diagnostics["coupled_target_saturation_active_set"] = active.clone()
            diagnostics["near_alignment_nullspace_disabled"] = (
                settling_alignment.clone()
            )
            self._height_last_coupled_diagnostics = diagnostics
            targets = bounded_joint_targets(
                current,
                delta,
                limits,
                joint_limit_margin_rad=config.joint_limit_margin_rad,
            )
            fixed_mask = torch.as_tensor(
                diagnostics["fixed_joint_mask"],
                device=self.device,
                dtype=torch.bool,
            )
            free_primary_delta = torch.as_tensor(
                diagnostics["scaled_free_joint_delta_rad"],
                device=self.device,
                dtype=current.dtype,
            )
            (
                targets,
                self._height_alignment_integral_reference,
                self._height_alignment_integral_active,
                self._height_alignment_integral_fixed_mask,
                integral_diagnostics,
            ) = bounded_persistent_joint_reference(
                reference=self._height_alignment_integral_reference,
                active=self._height_alignment_integral_active,
                previous_fixed_mask=self._height_alignment_integral_fixed_mask,
                current=current,
                bounded_targets=targets,
                free_primary_delta=free_primary_delta,
                fixed_mask=fixed_mask,
                enabled=settling_alignment,
                reset=retry_changed,
                position_limits=limits,
                position_headroom=headroom,
                gain=ALIGNMENT_INTEGRAL_GAIN,
                max_joint_delta_rad=config.max_joint_delta_rad,
                joint_limit_margin_rad=config.joint_limit_margin_rad,
            )
            self._height_last_alignment_integral_diagnostics = integral_diagnostics
            diagnostics.update(integral_diagnostics)
            ee_body_ids = [self._left_ee_body_id, self._right_ee_body_id]
            self._height_last_motion_diagnostics = {
                "desired_twist": twist.clone(),
                "jacobian": jacobian.clone(),
                "commanded_joint_delta": (targets - current).clone(),
                "gravity_torque": gravity.clone(),
                "gravity_position_bias": gravity_position_bias.clone(),
                "joint_current_before": current.clone(),
                "ee_position_before": self.robot.data.body_pos_w[:, ee_body_ids].clone(),
                "ee_quaternion_before": self.robot.data.body_quat_w[:, ee_body_ids].clone(),
            }
            selected = self._joint_targets[:, joint_ids]
            selected[active] = targets[active]
            self._joint_targets[:, joint_ids] = selected
            self._torso_hold_targets[active] = targets[active, :6]
            if hasattr(self, "_pregrasp_servo_targets"):
                arm_targets = targets[:, 6:].reshape(self.num_envs, 2, 7)
                self._pregrasp_servo_targets[active] = arm_targets[active]

        def _apply_action(self) -> None:
            super()._apply_action()
            cap = self._height_controller_config.workspace_torso_1_upper_rad
            if cap is None:
                return
            joint_ids = self._height_controlled_joint_ids
            applied = workspace_applied_joint_targets(
                self.robot.data.joint_pos_target[:, joint_ids], cap
            )
            torso_1_id = joint_ids[TORSO_1_CONTROLLED_INDEX]
            self.robot.set_joint_position_target(
                applied[:, [TORSO_1_CONTROLLED_INDEX]],
                joint_ids=[torso_1_id],
            )

        def _get_dones(self):
            terminated, truncated = super()._get_dones()
            snapshot = self.extras.get("terminal_snapshot")
            if isinstance(snapshot, dict):
                joint_ids = self._height_controlled_joint_ids
                state = controller_state_snapshot(
                    clearance_posture_reached=self._height_clearance_posture_reached,
                    pregrasp_lift_reached=self._pregrasp_lift_reached,
                    vertical_lift_active=self._height_last_vertical_lift_active,
                    coupled_control_active=self._height_last_coupled_active,
                    controlled_joint_current=self.robot.data.joint_pos[:, joint_ids],
                    controlled_joint_targets=self._joint_targets[:, joint_ids],
                    coupled_diagnostics=(
                        self._height_last_coupled_diagnostics
                        if self._height_last_coupled_diagnostics is not None
                        else self._height_last_insert_cap_diagnostics
                    ),
                )
                ee_body_ids = [self._left_ee_body_id, self._right_ee_body_id]
                ee_quaternion_after = self.robot.data.body_quat_w[:, ee_body_ids]
                if self._height_last_motion_diagnostics is None:
                    ee_rotation_delta = torch.zeros(
                        (self.num_envs, 2, 3), device=self.device
                    )
                else:
                    ee_rotation_delta = quat_box_minus(
                        ee_quaternion_after.reshape(-1, 4),
                        self._height_last_motion_diagnostics[
                            "ee_quaternion_before"
                        ].reshape(-1, 4),
                    ).reshape(self.num_envs, 2, 3)
                state.update(
                    controller_motion_snapshot(
                        self._height_last_motion_diagnostics,
                        joint_current_after=self.robot.data.joint_pos[:, joint_ids],
                        ee_position_after=self.robot.data.body_pos_w[:, ee_body_ids],
                        ee_rotation_delta=ee_rotation_delta,
                    )
                )
                snapshot["height_controller_state"] = state
            terminal_mask = terminated | truncated
            if torch.any(terminal_mask):
                self._clear_height_alignment_integral(terminal_mask)
            return terminated, truncated

        def _reset_idx(self, env_ids=None) -> None:
            super()._reset_idx(env_ids)
            if hasattr(self, "_height_preferred_posture"):
                self._height_preferred_posture = None
            if hasattr(self, "_height_last_coupled_active"):
                if env_ids is None:
                    env_ids = self.robot._ALL_INDICES
                self._height_last_coupled_active[env_ids] = False
                self._height_last_vertical_lift_active[env_ids] = False
                self._height_last_coupled_diagnostics = None
                self._height_last_insert_cap_diagnostics = None
                self._height_last_motion_diagnostics = None
                self._height_clearance_posture_reached[env_ids] = False
            if hasattr(self, "_height_vertical_lift_pose_active"):
                if env_ids is None:
                    env_ids = self.robot._ALL_INDICES
                self._height_vertical_lift_pose_active[env_ids] = False
                self._height_vertical_lift_pose_entered[env_ids] = False
            if hasattr(self, "_height_alignment_integral_active"):
                if env_ids is None:
                    env_ids = self.robot._ALL_INDICES
                self._clear_height_alignment_integral(env_ids)
                self._height_alignment_integral_retry_count[env_ids] = (
                    self._retry_count[env_ids]
                )
                self._height_last_alignment_integral_diagnostics = None

        def height_controller_report(self) -> dict[str, Any]:
            config = self._height_controller_config
            return {
                "controller": "coupled_damped_least_squares",
                "controlled_joint_order": "6_torso_7_left_arm_7_right_arm",
                "controlled_joint_names": [
                    self.robot.joint_names[joint_id]
                    for joint_id in self._height_controlled_joint_ids
                ],
                "physical_joint_position_limits_rad": (
                    self.robot.data.soft_joint_pos_limits[
                        :, self._height_controlled_joint_ids
                    ]
                    .detach()
                    .cpu()
                    .tolist()
                ),
                "controlled_dof": CONTROLLED_DOF,
                "task_dof": TASK_DOF,
                "phases_owned": ["PREGRASP", "CLOSE", "CHECK_LIFT", "ALIGN"],
                "pregrasp_clearance_owner": "frozen_collision_screened_joint_posture",
                "clearance_posture_tolerance_rad": (
                    CLEARANCE_POSTURE_TOLERANCE_RAD
                ),
                "coupled_control_begins_after_measured_joint_clearance": True,
                "pregrasp_vertical_only_until_measured_lift": False,
                "pregrasp_vertical_with_pose_hold_until_measured_lift": True,
                "vertical_lift_pose_hold": (
                    "entry_measured_wrist_xy_quaternion_with_safe_world_z"
                ),
                "vertical_lift_target_saturation_active_set": True,
                "coupled_target_saturation_active_set": True,
                "coupled_target_saturation_scope": (
                    "measured_clearance_pregrasp_close_check_lift_align"
                ),
                "insert_owner": "frozen_rj45_controller_with_torso_hold",
                "insert_arm_raw_cap_enabled": True,
                "insert_arm_joint_order": "7_left_arm_7_right_arm",
                "insert_arm_joint_names": [
                    self.robot.joint_names[joint_id]
                    for joint_id in self._arm_joint_ids
                ],
                "insert_arm_max_raw_delta_rad": INSERT_ARM_MAX_RAW_DELTA_RAD,
                "insert_arm_raw_cap_semantics": (
                    "current_plus_minus_min_remaining_effort_headroom_0p005_"
                    "intersect_gravity_reserved_raw_physical_limits"
                ),
                "insert_arm_command_reference_independent_clamp": True,
                "insert_arm_active_set": False,
                "insert_arm_source_controller_preserved": True,
                "residual_policy_before_insert": False,
                "simultaneous_bimanual_pickup": True,
                "sequential_pickup_implemented": False,
                "passive_cross_hand_collision_monitor": True,
                "damping": config.damping,
                "max_joint_delta_rad": config.max_joint_delta_rad,
                "workspace_torso_1_upper_rad": (
                    config.workspace_torso_1_upper_rad
                ),
                "workspace_constraint_semantics": (
                    "positive_gravity_bias_reserved_raw_limit_and_final_drive_cap_"
                    "physical_soft_limits_unchanged"
                ),
                "workspace_final_drive_cap_enabled": (
                    config.workspace_torso_1_upper_rad is not None
                ),
                "workspace_positive_gravity_bias_reserved": (
                    config.workspace_torso_1_upper_rad is not None
                ),
                "all_joint_gravity_bias_reserved": True,
                "gravity_reserved_raw_limit_semantics": (
                    "physical_intersection_physical_minus_position_bias"
                ),
                "nullspace_gain": config.nullspace_gain,
                "nullspace_projector": "svd_moore_penrose_task_nullspace",
                "joint_limit_margin_rad": config.joint_limit_margin_rad,
                "joint_limit_recovery": (
                    "bounded_one_step_overshoot_with_reduced_jacobian_active_set"
                ),
                "joint_limit_constraint_resolution": (
                    "monotonic_reduced_jacobian_resolve_max_20_not_component_clip"
                ),
                "align_target_saturation_active_set": True,
                "common_scale_semantics": (
                    "boundary_hold_deltas_fixed_free_joint_direction_shared_scale_"
                    "held_motion_excluded_from_task_prediction"
                ),
                "target_saturated_hold_task_assumption": "zero_measured_motion",
                "near_alignment_nullspace_disabled": True,
                "near_alignment_linear_error_m": ALIGN_SETTLE_LINEAR_ERROR_M,
                "near_alignment_angular_error_rad": (
                    ALIGN_SETTLE_ANGULAR_ERROR_RAD
                ),
                "near_alignment_persistent_raw_reference": True,
                "alignment_integral_gain": ALIGNMENT_INTEGRAL_GAIN,
                "alignment_integral_source": (
                    "scaled_free_dls_primary_with_settle_nullspace_suppressed"
                ),
                "alignment_integral_anti_windup": (
                    "current_effort_headroom_intersect_gravity_reserved_raw_limits_"
                    "and_existing_max_joint_step"
                ),
                "alignment_integral_fixed_axis_semantics": (
                    "fixed_and_target_saturated_axes_rebased_without_integration"
                ),
                "alignment_integral_reset_semantics": (
                    "gate_exit_phase_retry_reset_terminal"
                ),
                "desired_translation_source": (
                    "frozen_world_target_minus_robot_body_pos_w_after_rj45_orientation_gate"
                ),
                "desired_rotation_source": (
                    "isaaclab_quat_box_minus_target_world_quat_body_quat_w"
                ),
                "jacobian_source": (
                    "physx_articulation_view_left_right_ee_body_rows"
                ),
                "task_vector_order": (
                    "left_linear_angular_then_right_linear_angular"
                ),
            }

    HeightCoupledControllerEnv.__name__ = f"HeightCoupled{base_cls.__name__}"
    HeightCoupledControllerEnv.__qualname__ = HeightCoupledControllerEnv.__name__
    return HeightCoupledControllerEnv


__all__ = [
    "ALIGNMENT_INTEGRAL_GAIN",
    "ALIGN_SETTLE_ANGULAR_ERROR_RAD",
    "ALIGN_SETTLE_LINEAR_ERROR_M",
    "ARM_DOF",
    "CLEARANCE_POSTURE_TOLERANCE_RAD",
    "CONTROLLED_DOF",
    "INSERT_ARM_MAX_RAW_DELTA_RAD",
    "TASK_DOF",
    "TORSO_1_CONTROLLED_INDEX",
    "VERTICAL_LIFT_ROTATION_BOUND_RAD",
    "VERTICAL_LIFT_TRANSLATION_BOUND_M",
    "CoupledControllerConfig",
    "alignment_settle_mask",
    "bounded_insert_arm_references",
    "bounded_joint_targets",
    "bounded_persistent_joint_reference",
    "bounded_posture_targets",
    "clearance_posture_mask",
    "controlled_joint_ids",
    "controller_config",
    "controller_motion_snapshot",
    "controller_state_snapshot",
    "coupled_control_mask",
    "coupled_dls_step",
    "coupled_target_saturation_mask",
    "initial_clearance_joint_positions",
    "make_height_controller_env_type",
    "stack_bimanual_jacobian",
    "socket_at_assembly_goal",
    "suppress_settle_nullspace",
    "update_vertical_lift_pose_latch",
    "vertical_lift_mask",
    "vertical_lift_pose_twist",
    "vertical_only_twist",
    "workspace_applied_joint_targets",
    "workspace_constrained_joint_limits",
    "workspace_raw_reference_joint_limits",
]
