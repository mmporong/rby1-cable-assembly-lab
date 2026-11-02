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


def coupled_control_mask(
    phase: Any,
    lift_reached: Any,
    *,
    pregrasp_phase: int,
    align_phase: int,
):
    """Enable coupled IK only after measured PREGRASP clearance is reached."""

    active = phase <= align_phase
    lifting_to_clearance = (phase == pregrasp_phase) & ~lift_reached
    return active & ~lifting_to_clearance


def controller_state_snapshot(
    *,
    pregrasp_lift_reached: Any,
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
        "pregrasp_lift_reached": copied(pregrasp_lift_reached),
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
    return_diagnostics: bool = False,
):
    """Solve coupled DLS with nullspace posture and one shared safety scale.

    Outward components at saturated joints are removed first.  The remaining
    feasible components retain one shared direction under step, effort, and
    joint-limit bounds.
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

    task_identity = np.broadcast_to(
        np.eye(TASK_DOF, dtype=jacobian_np.dtype),
        (batch, TASK_DOF, TASK_DOF),
    )
    lhs = jacobian_np @ np.swapaxes(jacobian_np, 1, 2) + damping**2 * task_identity
    jacobian_inverse = np.swapaxes(jacobian_np, 1, 2) @ np.linalg.solve(lhs, task_identity)
    primary = (jacobian_inverse @ twist_np[:, :, None])[:, :, 0]
    left_vectors, singular_values, right_vectors_t = np.linalg.svd(
        jacobian_np, full_matrices=False
    )
    singular_tolerance = (
        np.finfo(jacobian_np.dtype).eps
        * max(TASK_DOF, CONTROLLED_DOF)
        * singular_values[:, :1]
    )
    inverse_singular_values = np.divide(
        1.0,
        singular_values,
        out=np.zeros_like(singular_values),
        where=singular_values > singular_tolerance,
    )
    exact_jacobian_inverse = np.swapaxes(right_vectors_t, 1, 2) @ (
        inverse_singular_values[:, :, None] * np.swapaxes(left_vectors, 1, 2)
    )
    joint_identity = np.broadcast_to(
        np.eye(CONTROLLED_DOF, dtype=jacobian_np.dtype),
        (batch, CONTROLLED_DOF, CONTROLLED_DOF),
    )
    projector = joint_identity - exact_jacobian_inverse @ jacobian_np
    nullspace = (
        projector @ (nullspace_gain * (preferred_np - current_np))[:, :, None]
    )[:, :, 0]
    unscaled = primary + nullspace

    lower_safe = lower + joint_limit_margin_rad
    upper_safe = upper - joint_limit_margin_rad
    outward_saturated = ((unscaled < 0) & (current_np <= lower_safe)) | (
        (unscaled > 0) & (current_np >= upper_safe)
    )
    constrained = np.where(outward_saturated, 0.0, unscaled)
    positive_room = np.maximum(upper_safe - current_np, 0.0)
    negative_room = np.maximum(current_np - lower_safe, 0.0)
    directional_room = np.where(constrained >= 0, positive_room, negative_room)
    allowed = np.minimum(np.full_like(constrained, max_joint_delta_rad), directional_room)
    if headroom_np is not None:
        if np.any(headroom_np < 0):
            raise RuntimeError("position headroom cannot be negative")
        allowed = np.minimum(allowed, headroom_np)
    magnitude = np.abs(constrained)
    epsilon = np.finfo(constrained.dtype).eps
    ratio = np.divide(
        allowed,
        np.maximum(magnitude, epsilon),
        out=np.full_like(allowed, np.inf),
        where=magnitude > epsilon,
    )
    scale = np.minimum(
        np.ones((batch, 1), dtype=unscaled.dtype),
        np.min(ratio, axis=1, keepdims=True),
    )
    delta_np = constrained * scale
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
    from isaaclab.utils.math import quat_apply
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
            self._height_preferred_posture = None
            self._height_last_coupled_active = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            self._height_last_coupled_diagnostics = None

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
            active = coupled_control_mask(
                self._phase,
                self._pregrasp_lift_reached,
                pregrasp_phase=int(AssemblyPhase.PREGRASP),
                align_phase=int(AssemblyPhase.ALIGN),
            )
            self._height_last_coupled_active = active.clone()
            if not torch.any(active):
                self._height_last_coupled_diagnostics = None
                return

            left_twist, right_twist = self._desired_ee_twists()
            twist = torch.cat((left_twist, right_twist), dim=1)
            joint_ids = self._height_controlled_joint_ids
            jacobian = stack_bimanual_jacobian(
                self.robot.root_physx_view.get_jacobians(),
                self._left_ee_jacobian_id,
                self._right_ee_jacobian_id,
                joint_ids,
            )
            current = self.robot.data.joint_pos[:, joint_ids]
            limits = self.robot.data.soft_joint_pos_limits[:, joint_ids]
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
                return_diagnostics=True,
            )
            self._height_last_coupled_diagnostics = diagnostics
            targets = bounded_joint_targets(
                current,
                delta,
                limits,
                joint_limit_margin_rad=config.joint_limit_margin_rad,
            )
            selected = self._joint_targets[:, joint_ids]
            selected[active] = targets[active]
            self._joint_targets[:, joint_ids] = selected
            self._torso_hold_targets[active] = targets[active, :6]
            if hasattr(self, "_pregrasp_servo_targets"):
                arm_targets = targets[:, 6:].reshape(self.num_envs, 2, 7)
                self._pregrasp_servo_targets[active] = arm_targets[active]

        def _get_dones(self):
            terminated, truncated = super()._get_dones()
            snapshot = self.extras.get("terminal_snapshot")
            if isinstance(snapshot, dict):
                joint_ids = self._height_controlled_joint_ids
                snapshot["height_controller_state"] = controller_state_snapshot(
                    pregrasp_lift_reached=self._pregrasp_lift_reached,
                    coupled_control_active=self._height_last_coupled_active,
                    controlled_joint_current=self.robot.data.joint_pos[:, joint_ids],
                    controlled_joint_targets=self._joint_targets[:, joint_ids],
                    coupled_diagnostics=self._height_last_coupled_diagnostics,
                )
            return terminated, truncated

        def _reset_idx(self, env_ids=None) -> None:
            super()._reset_idx(env_ids)
            if hasattr(self, "_height_preferred_posture"):
                self._height_preferred_posture = None
            if hasattr(self, "_height_last_coupled_active"):
                if env_ids is None:
                    env_ids = self.robot._ALL_INDICES
                self._height_last_coupled_active[env_ids] = False
                self._height_last_coupled_diagnostics = None

        def height_controller_report(self) -> dict[str, Any]:
            config = self._height_controller_config
            return {
                "controller": "coupled_damped_least_squares",
                "controlled_joint_order": "6_torso_7_left_arm_7_right_arm",
                "controlled_dof": CONTROLLED_DOF,
                "task_dof": TASK_DOF,
                "phases_owned": ["PREGRASP", "CLOSE", "CHECK_LIFT", "ALIGN"],
                "pregrasp_clearance_owner": "frozen_collision_screened_joint_posture",
                "coupled_control_begins_after_measured_lift": True,
                "insert_owner": "frozen_rj45_controller_with_torso_hold",
                "residual_policy_before_insert": False,
                "simultaneous_bimanual_pickup": True,
                "sequential_pickup_implemented": False,
                "passive_cross_hand_collision_monitor": True,
                "damping": config.damping,
                "max_joint_delta_rad": config.max_joint_delta_rad,
                "nullspace_gain": config.nullspace_gain,
                "nullspace_projector": "svd_moore_penrose_task_nullspace",
                "joint_limit_margin_rad": config.joint_limit_margin_rad,
                "joint_limit_recovery": (
                    "bounded_one_step_overshoot_with_outward_active_set"
                ),
            }

    HeightCoupledControllerEnv.__name__ = f"HeightCoupled{base_cls.__name__}"
    HeightCoupledControllerEnv.__qualname__ = HeightCoupledControllerEnv.__name__
    return HeightCoupledControllerEnv


__all__ = [
    "CONTROLLED_DOF",
    "TASK_DOF",
    "CoupledControllerConfig",
    "bounded_joint_targets",
    "coupled_control_mask",
    "controller_state_snapshot",
    "controller_config",
    "controlled_joint_ids",
    "coupled_dls_step",
    "initial_clearance_joint_positions",
    "make_height_controller_env_type",
    "stack_bimanual_jacobian",
]
