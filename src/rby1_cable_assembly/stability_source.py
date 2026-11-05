"""Velocity input selection for the frozen mating stability evaluator.

The frozen evaluator decides success from reported solver velocities. While a
part is held by friction those values can stay far above the limit although the
pose does not move, so a run may select velocities measured from pose changes.
The evaluator, its limits and its geometry checks stay exactly as frozen; only
the velocity tensor it receives changes, and the solver values stay on record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

PHYSX_REPORTED = "physx_reported"
POSE_DIFFERENCE = "pose_difference"
STABILITY_VELOCITY_SOURCES = (PHYSX_REPORTED, POSE_DIFFERENCE)
HISTORY_EVERY_WINDOWS = 30


def stability_velocity_source(connector: dict[str, Any] | None) -> str:
    """Return the configured source; the frozen behaviour is the default."""

    source = (connector or {}).get("stability_velocity_source", PHYSX_REPORTED)
    if source not in STABILITY_VELOCITY_SOURCES:
        raise ValueError(f"unknown stability velocity source: {source!r}")
    return source


def pose_difference_link_velocities(poses_world_wxyz: Any, dt_s: float) -> np.ndarray:
    """Measure link velocities from consecutive poses.

    ``poses_world_wxyz`` has shape ``(num_envs, samples, bodies, 7)``. Each sample
    gets the velocity of the interval that starts at it and the last sample reuses
    the final interval. Fewer than two samples give NaN so that the frozen finite
    check fails closed.
    """

    if not dt_s > 0.0:
        raise ValueError("pose difference requires a positive time step")
    poses = np.asarray(poses_world_wxyz, dtype=np.float64)
    if poses.ndim != 4 or poses.shape[-1] != 7:
        raise ValueError("poses must have shape (num_envs, samples, bodies, 7)")
    if poses.shape[1] < 2:
        return np.full(poses.shape[:-1] + (6,), np.nan, dtype=np.float64)
    linear = (poses[:, 1:, :, :3] - poses[:, :-1, :, :3]) / dt_s
    w0, xyz0 = poses[:, :-1, :, 3:4], -poses[:, :-1, :, 4:]
    w1, xyz1 = poses[:, 1:, :, 3:4], poses[:, 1:, :, 4:]
    # World-frame rotation between samples: q1 * conjugate(q0).
    w = w1 * w0 - np.sum(xyz1 * xyz0, axis=-1, keepdims=True)
    xyz = w1 * xyz0 + w0 * xyz1 + np.cross(xyz1, xyz0)
    flip = np.where(w < 0.0, -1.0, 1.0)
    w, xyz = w * flip, xyz * flip
    sine = np.linalg.norm(xyz, axis=-1, keepdims=True)
    angle_per_sine = 2.0 * np.ones_like(sine)
    moving = sine > 1.0e-12
    angle_per_sine[moving] = (2.0 * np.arctan2(sine, w))[moving] / sine[moving]
    intervals = np.concatenate((linear, xyz * angle_per_sine / dt_s), axis=-1)
    return np.concatenate((intervals, intervals[:, -1:]), axis=1)


def _numpy(value: Any) -> np.ndarray:
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _peak(current: float | None, values: np.ndarray) -> float | None:
    if values.size == 0 or not np.isfinite(values).any():
        return current
    peak = float(np.nanmax(values))
    return peak if current is None else max(current, peak)


@dataclass
class StabilityTrace:
    """Both velocity views at every evaluated window, for the run report."""

    windows_evaluated: int = 0
    windows_at_depth: int = 0
    last: dict[str, float] = field(default_factory=dict)
    peak_at_depth: dict[str, float | None] = field(default_factory=dict)
    history: list[dict[str, float]] = field(default_factory=list)

    def record(self, measured: dict[str, Any], reported: dict[str, Any], min_depth_m: float) -> None:
        depth = _numpy(measured["depth_m"])
        at_depth = depth >= min_depth_m
        self.windows_evaluated += 1
        self.windows_at_depth += int(bool(at_depth.any()))
        for prefix, result in (("pose_difference", measured), ("physx_reported", reported)):
            for suffix in ("relative_linear_speed_m_s", "relative_angular_speed_rad_s"):
                speeds = _numpy(result[suffix])
                key = f"{prefix}_{suffix}"
                self.last[key] = float(speeds[..., -1].max())
                self.peak_at_depth[key] = _peak(self.peak_at_depth.get(key), speeds[at_depth])
        if self.windows_evaluated % HISTORY_EVERY_WINDOWS == 1:
            self.history.append({"window": self.windows_evaluated, "depth_m": float(depth[..., -1].max()),
                                 **self.last})

    def report(self, physics_dt_s: float) -> dict[str, Any]:
        return {
            "velocity_source": POSE_DIFFERENCE,
            "evaluator": "frozen evaluate_mating_stability_samples, velocity input replaced at runtime",
            "limits_changed": False,
            "physics_dt_s": physics_dt_s,
            "windows_evaluated": self.windows_evaluated,
            "windows_at_depth": self.windows_at_depth,
            "last_sample": dict(self.last),
            "peak_at_depth": dict(self.peak_at_depth),
            "history": list(self.history),
        }


def make_pose_difference_evaluator(
    evaluate: Callable[..., dict[str, Any]],
    physics_dt_s: float,
    trace: StabilityTrace,
) -> Callable[..., dict[str, Any]]:
    """Wrap the frozen evaluator so pose changes decide and solver values are recorded."""

    def evaluate_with_pose_difference(poses_world_wxyz, link_velocities_world, *frames, **limits):
        measured = pose_difference_link_velocities(_numpy(poses_world_wxyz), physics_dt_s)
        if hasattr(link_velocities_world, "new_tensor"):
            measured = link_velocities_world.new_tensor(measured)
        decision = evaluate(poses_world_wxyz, measured, *frames, **limits)
        reported = evaluate(poses_world_wxyz, link_velocities_world, *frames, **limits)
        trace.record(decision, reported, limits["min_depth_m"])
        return decision

    return evaluate_with_pose_difference
