"""Coupled torso and arm control for height-varying RB-Y1 assembly cases.

The frozen RJ45 environment remains responsible for the collision-screened
initial arm clearance, phase transitions, grippers, contact evaluation, and
insertion.  After measured PREGRASP clearance, this module replaces the joint
target calculation through ALIGN with one 20-DoF solve.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


CONTROLLED_DOF = 20
TASK_DOF = 12
ARM_DOF = 7
TORSO_1_CONTROLLED_INDEX = 1
CLEARANCE_POSTURE_TOLERANCE_RAD = 0.003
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
    return CoupledControllerConfig(
        damping=float(block.get("damping", fallback.dls_damping)),
        max_joint_delta_rad=float(
            block.get("max_joint_delta_rad", fallback.max_joint_delta_rad)
        ),
        nullspace_gain=float(block.get("nullspace_gain", 0.05)),
        joint_limit_margin_rad=float(block.get("joint_limit_margin_rad", 1.0e-4)),
        preferred_joint_positions_rad=preferred,
        workspace_torso_1_upper_rad=(
            None
            if block.get("workspace_torso_1_upper_rad") is None
            else float(block["workspace_torso_1_upper_rad"])
        ),
    )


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
    """Reserve positive gravity bias below the final torso_1 drive cap."""

    result = workspace_constrained_joint_limits(
        physical_limits, torso_1_upper_rad
    )
    if torso_1_upper_rad is None:
        return result
    if gravity_position_bias_rad.shape != physical_limits.shape[:-1]:
        raise ValueError("gravity position bias must have shape B x 20")
    if hasattr(gravity_position_bias_rad, "clamp_min"):
        positive_bias = gravity_position_bias_rad[
            ..., TORSO_1_CONTROLLED_INDEX
        ].clamp_min(0.0)
        reserved_upper = result[..., TORSO_1_CONTROLLED_INDEX, 1].minimum(
            torso_1_upper_rad - positive_bias
        )
        invalid = reserved_upper <= result[..., TORSO_1_CONTROLLED_INDEX, 0]
        if bool(invalid.any()):
            raise ValueError("gravity reservation leaves no torso_1 range")
    else:
        bias_np = np.asarray(gravity_position_bias_rad)
        if not np.isfinite(bias_np).all():
            raise RuntimeError("gravity position bias must be finite")
        positive_bias = np.maximum(
            bias_np[..., TORSO_1_CONTROLLED_INDEX], 0.0
        )
        reserved_upper = np.minimum(
            result[..., TORSO_1_CONTROLLED_INDEX, 1],
            torso_1_upper_rad - positive_bias,
        )
        if np.any(reserved_upper <= result[..., TORSO_1_CONTROLLED_INDEX, 0]):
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
        fixed_delta: np.ndarray,
    ) -> np.ndarray:
        candidate = np.zeros(CONTROLLED_DOF, dtype=current_np.dtype)
        free = np.flatnonzero(~fixed)
        if free.size == 0:
            return candidate
        reduced_jacobian = jacobian_np[env_index][:, free]
        residual_twist = twist_np[env_index].copy()
        if np.any(fixed):
            residual_twist -= (
                jacobian_np[env_index][:, fixed] @ fixed_delta[fixed]
            )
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
            candidate = reduced_candidate(env_index, fixed, fixed_delta)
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
    delta_np = fixed_deltas + constrained * scale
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
    from rby1_assembly.isaac_env import AssemblyPhase, GRASP_CENTER_IN_WRIST_M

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
            self._height_last_motion_diagnostics = None

        def _preferred_posture(self, current):
            configured = self._height_controller_config.preferred_joint_positions_rad
            if configured is not None:
                return torch.tensor(
                    configured, device=self.device, dtype=current.dtype
                ).expand_as(current)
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
            return left_target, right_target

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

        def _pre_physics_step(self, actions) -> None:
            active_before = self._phase <= int(AssemblyPhase.ALIGN)
            if torch.any(active_before) and torch.any(actions[active_before].abs() > 1.0e-9):
                raise ValueError(
                    "height coupled controller accepts zero residual actions before INSERT"
                )
            super()._pre_physics_step(actions)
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
            if not torch.any(active):
                self._height_last_coupled_diagnostics = None
                self._height_last_motion_diagnostics = None
                return

            left_twist, right_twist = self._desired_ee_twists()
            twist = torch.cat((left_twist, right_twist), dim=1)
            twist = vertical_only_twist(twist, lifting_vertically)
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
                self._preferred_posture(current),
                limits,
                damping=config.damping,
                max_joint_delta_rad=config.max_joint_delta_rad,
                nullspace_gain=config.nullspace_gain,
                joint_limit_margin_rad=config.joint_limit_margin_rad,
                position_headroom=headroom,
                target_saturation_active=(
                    self._phase == int(AssemblyPhase.ALIGN)
                ),
                return_diagnostics=True,
            )
            self._height_last_coupled_diagnostics = diagnostics
            targets = bounded_joint_targets(
                current,
                delta,
                limits,
                joint_limit_margin_rad=config.joint_limit_margin_rad,
            )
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
                    coupled_diagnostics=self._height_last_coupled_diagnostics,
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
                self._height_last_motion_diagnostics = None
                self._height_clearance_posture_reached[env_ids] = False

        def height_controller_report(self) -> dict[str, Any]:
            config = self._height_controller_config
            return {
                "controller": "coupled_damped_least_squares",
                "controlled_joint_order": "6_torso_7_left_arm_7_right_arm",
                "controlled_dof": CONTROLLED_DOF,
                "task_dof": TASK_DOF,
                "phases_owned": ["PREGRASP", "CLOSE", "CHECK_LIFT", "ALIGN"],
                "pregrasp_clearance_owner": "frozen_collision_screened_joint_posture",
                "clearance_posture_tolerance_rad": (
                    CLEARANCE_POSTURE_TOLERANCE_RAD
                ),
                "coupled_control_begins_after_measured_joint_clearance": True,
                "pregrasp_vertical_only_until_measured_lift": True,
                "insert_owner": "frozen_rj45_controller_with_torso_hold",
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
                    "boundary_hold_deltas_fixed_free_joint_direction_shared_scale"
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
    "ARM_DOF",
    "CLEARANCE_POSTURE_TOLERANCE_RAD",
    "CONTROLLED_DOF",
    "TASK_DOF",
    "TORSO_1_CONTROLLED_INDEX",
    "CoupledControllerConfig",
    "bounded_joint_targets",
    "bounded_posture_targets",
    "clearance_posture_mask",
    "coupled_control_mask",
    "controller_motion_snapshot",
    "controller_state_snapshot",
    "controller_config",
    "controlled_joint_ids",
    "coupled_dls_step",
    "initial_clearance_joint_positions",
    "make_height_controller_env_type",
    "stack_bimanual_jacobian",
    "vertical_lift_mask",
    "vertical_only_twist",
    "workspace_applied_joint_targets",
    "workspace_constrained_joint_limits",
    "workspace_raw_reference_joint_limits",
]
