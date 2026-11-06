"""Nominal zero-residual RJ45 rollout with a resettable physical cable."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import traceback
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from .assets import resolve_assets, source_snapshot
from .physical_cable import (
    PhysicalCableConfig,
    assert_view_paths,
    author_physical_cable,
)

ARTIFACT_TYPE = "nominal_zero_residual_rollout_with_physical_cable"
NO_CABLE_ARTIFACT_TYPE = "nominal_zero_residual_rollout_without_physical_cable"
CONDITION = "frozen_rj45_v1_nominal_height_train_seed_bounded_reset_perturbation"
PLUG_LOCAL_CABLE_ANCHOR_M = (0.0, -0.01637, 0.0005)
VIDEO_CAMERA = {
    "eye_world_m": (2.35, -2.1, 1.75),
    "lookat_world_m": (0.35, 0.0, 0.86),
    "focal_length_mm": 30.0,
}
PRESENTATION_CAMERAS = {
    "wide": {
        "eye_world_m": (2.60, 0.10, 1.58),
        "lookat_world_m": (0.35, 0.00, 0.82),
        "focal_length_mm": 30.0,
    },
    "close": {
        "eye_world_m": (1.65, -0.02, 0.98),
        "lookat_world_m": (0.40, -0.022, 0.90),
        "focal_length_mm": 32.0,
        "reference_assembly_z_m": 0.90,
    },
}
PRESENTATION_GATE = {
    "enter_distance_m": 0.20,
    "enter_midpoint_distance_m": 0.15,
    "enter_consecutive_captures": 3,
    "return_distance_m": 0.28,
}
PRESENTATION_GROUND = {
    "root_path": "/World/Ground",
    "material_path": "/World/BaselinePresentationLooks/SlateGround",
    "rgb": (0.42, 0.45, 0.48),
    "roughness": 0.75,
}
# USD's default near plane is 1 m, which cuts open anything closer to the camera.
RUNTIME_CAMERA_CLIPPING_M = (0.02, 100.0)
# Close and moving: nearby perspective and parallax are what make the connectors read in depth.
# Azimuth is measured from +x (the bench front) toward +y; each range sweeps over duration_steps.
# The close shot ends between the two hands, the only side their fingers leave the seam open.
TABLETOP_ORBIT_SHOTS = {
    "grasp_plug": {"azimuth_deg": (-68.0, -38.0), "elevation_deg": (16.0, 12.0), "distance_m": 0.42,
                   "focal_length_mm": (50.0, 50.0), "lookat_offset_m": (0.0, 0.0, 0.04),
                   "duration_steps": 170},
    "grasp_socket": {"azimuth_deg": (62.0, 40.0), "elevation_deg": (12.0, 8.0), "distance_m": 0.42,
                     "focal_length_mm": (50.0, 50.0), "lookat_offset_m": (0.0, 0.0, 0.05),
                     "duration_steps": 150},
    "close": {"azimuth_deg": (-40.0, 12.0), "elevation_deg": (-12.0, 6.0), "distance_m": 0.40,
              "focal_length_mm": (50.0, 85.0), "lookat_offset_m": (0.0, -0.015, 0.0),
              "duration_steps": 900},
}
TABLETOP_GRASP_GATE = {"enter_wrist_to_plug_m": 0.31, "leave_socket_lift_m": 0.065}
VIDEO_RESOLUTIONS = {
    "640x360": (640, 360),
    "960x540": (960, 540),
    "1920x1080": (1920, 1080),
    "2560x1440": (2560, 1440),
    "3840x2160": (3840, 2160),
}
CONTROLLER_SNAPSHOT_FIELDS = (
    "terminal_mask", "timestamp_s", "phase", "phase_name_by_code",
    "object_order", "object_poses_world_wxyz", "ee_poses_world_wxyz",
    "revolute_joint_names", "revolute_joint_positions_rad",
    "raw_joint_reference_rad", "applied_joint_position_target_rad",
    "model_gravity_torque_nm",
    "gripper_joint_names", "gripper_positions_m", "grip_proven",
    "controller_grip_proven", "grip_live", "finger_contact_force_n",
    "finger_non_target_force_w",
    "contact_force_proxy_n", "grip_contact_force_peak_n",
    "insertion_contact_force_n", "insertion_contact_load_n",
    "forbidden_robot_body_names", "forbidden_robot_forces_w",
    "forbidden_palm_forces_w", "forbidden_contact",
    "forbidden_contact_load_n", "forbidden_contact_load_peak_n",
    "forbidden_contact_load_source", "termination_reason_code",
    "termination_reason_by_code", "independent_eval_valid",
    "independent_eval_success", "evaluation", "height_controller_state",
)


def _deadline(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("deadline UTC must be ISO-8601") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("deadline UTC must include a timezone")
    return parsed.astimezone(UTC)


def _deadline_ok(value: datetime | None) -> bool:
    return value is None or datetime.now(UTC) <= value


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--deadline-utc", type=_deadline)
    parser.add_argument("--max-control-steps", type=int)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--cable-mode", choices=("physical", "none"), default="physical")
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-presentation", action="store_true")
    parser.add_argument("--render-every", type=int, default=10)
    parser.add_argument("--video-resolution", choices=tuple(VIDEO_RESOLUTIONS))
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument("--require-success", action="store_true")
    parser.add_argument("--height-mode", choices=("nominal",), default="nominal")
    args = parser.parse_args()
    if args.max_control_steps is not None and args.max_control_steps <= 0:
        parser.error("--max-control-steps must be positive")
    if args.sample_every <= 0:
        parser.error("--sample-every must be positive")
    if args.render_every <= 0:
        parser.error("--render-every must be positive")
    if args.video_fps <= 0:
        parser.error("--video-fps must be positive")
    if args.video_presentation and not args.record_video:
        parser.error("--video-presentation requires --record-video")
    if args.video_resolution is None:
        args.video_resolution = "1920x1080" if args.video_presentation else "960x540"
    return args


def _load_nominal_contract(source_root: Path, height_mode: str) -> tuple[Path, dict[str, Any]]:
    if height_mode != "nominal":
        raise ValueError("height variation is not validated by the frozen nominal controller")
    assets = resolve_assets(source_root)
    path = assets.source_root / "configs/tasks/rj45-v1.json"
    task = json.loads(path.read_text(encoding="utf-8"))
    if task.get("task_id") != "rj45-v1" or task.get("data", {}).get("train_seed") is None:
        raise ValueError("baseline adapter requires frozen rj45-v1 with its train seed")
    if "cable dynamics" not in str(task.get("scope", "")):
        raise ValueError("frozen task no longer records its cable-dynamics boundary")
    return path, task


def _quat_y_to_xyzw(direction: Sequence[float]) -> np.ndarray:
    direction = np.asarray(direction, dtype=np.float64)
    if direction.shape != (3,) or not np.isfinite(direction).all():
        raise ValueError("link direction must be a finite three-vector")
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-12:
        raise ValueError("link direction must be non-zero")
    direction /= norm
    dot = float(np.dot((0.0, 1.0, 0.0), direction))
    if dot < -0.999999:
        return np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32)
    xyz = np.cross((0.0, 1.0, 0.0), direction)
    wxyz = np.asarray((1.0 + dot, *xyz), dtype=np.float64)
    wxyz /= np.linalg.norm(wxyz)
    return np.asarray((*wxyz[1:], wxyz[0]), dtype=np.float32)


def link_reset_transforms_xyzw(boundaries: Sequence[Sequence[float]]) -> np.ndarray:
    points = np.asarray(boundaries, dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("cable boundaries must have finite shape (N+1, 3)")
    directions = np.diff(points, axis=0)
    if np.any(np.linalg.norm(directions, axis=1) <= 1e-12):
        raise ValueError("cable boundaries contain a zero-length link")
    centers = ((points[:-1] + points[1:]) * 0.5).astype(np.float32)
    return np.concatenate((centers, np.stack([_quat_y_to_xyzw(v) for v in directions])), axis=1)


def _single_true(value: Any) -> bool:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    array = np.asarray(value)
    return array.size == 1 and bool(array.reshape(-1)[0])


def independent_success_from_snapshot(snapshot: dict[str, Any]) -> bool:
    return bool(
        _single_true(snapshot.get("terminal_mask"))
        and _single_true(snapshot.get("independent_eval_valid"))
        and _single_true(snapshot.get("independent_eval_success"))
    )


def _json_value(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
    if isinstance(value, np.ndarray):
        return value.item() if value.size == 1 else value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_json_value(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl_record(stream, value: dict[str, Any]) -> None:
    stream.write(json.dumps(_json_value(value), allow_nan=False) + "\n")
    stream.flush()


def _env_scalar(value: Any, env_index: int = 0) -> Any:
    normalized = _json_value(value)
    if isinstance(normalized, list):
        if not normalized:
            raise ValueError("environment tensor is empty")
        return normalized[env_index]
    return normalized


def controller_sample_from_snapshot(
    snapshot: dict[str, Any], control_step: int, thresholds: dict[str, float]
) -> dict[str, Any]:
    """Select raw controller/contact evidence without recomputing simulator state."""
    if not isinstance(snapshot, dict) or "phase" not in snapshot:
        raise RuntimeError("controller telemetry requires a live terminal_snapshot")
    selected = {key: snapshot.get(key) for key in CONTROLLER_SNAPSHOT_FIELDS}
    phase_code = int(_env_scalar(snapshot["phase"]))
    names = _json_value(snapshot.get("phase_name_by_code", {}))
    phase_name = names.get(str(phase_code), names.get(phase_code, "unknown"))
    reason_code = int(_env_scalar(snapshot.get("termination_reason_code", [0])))
    reasons = _json_value(snapshot.get("termination_reason_by_code", {}))
    return {
        "control_step": control_step,
        "phase_code": phase_code,
        "phase_name": phase_name,
        "termination_reason": reasons.get(str(reason_code), reasons.get(reason_code, "unknown")),
        "thresholds_n": dict(thresholds),
        "force_sources": {
            "forbidden_contact": snapshot.get("forbidden_contact_load_source"),
            "hard_contact": "max_grip_or_plug_socket_contact_load",
        },
        "snapshot": selected,
    }


def write_timed_ffconcat(
    path: Path, frame_records: Sequence[dict[str, Any]], fps: int
) -> float:
    """Write a concat manifest whose duration follows simulator timestamps."""
    if not frame_records or fps <= 0:
        raise ValueError("timed video requires frames and a positive fps")
    timestamps = [float(record["timestamp_s"]) for record in frame_records]
    if not all(math.isfinite(value) for value in timestamps) or timestamps[0] < 0:
        raise ValueError("video timestamps must be finite and non-negative")
    if any(right <= left for left, right in pairwise(timestamps)):
        raise ValueError("video timestamps must increase strictly")

    def quoted(frame_path: Any) -> str:
        escaped = str(Path(frame_path).resolve()).replace("'", "'\\''")
        return f"'{escaped}'"

    final_hold_s = 1.0 / fps
    lines = ["ffconcat version 1.0"]
    for index, record in enumerate(frame_records):
        lines.append(f"file {quoted(record['path'])}")
        duration = (timestamps[index + 1] - timestamps[index]
                    if index + 1 < len(timestamps) else final_hold_s)
        lines.append(f"duration {duration:.9f}")
    lines.append(f"file {quoted(frame_records[-1]['path'])}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return timestamps[-1] - timestamps[0] + final_hold_s


def resolve_ffmpeg_executable() -> tuple[str, str]:
    system = shutil.which("ffmpeg")
    if system is not None:
        return system, "system_path_ffmpeg"
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise RuntimeError("ffmpeg is absent from PATH and imageio_ffmpeg is unavailable") from error
    bundled = Path(imageio_ffmpeg.get_ffmpeg_exe())
    if not bundled.is_file():
        raise RuntimeError(f"imageio_ffmpeg executable is unavailable: {bundled}")
    return str(bundled), "imageio_ffmpeg_bundled_executable"


def _subprocess_timeout(deadline_utc: datetime | None, cap_s: float) -> float:
    if deadline_utc is None:
        return cap_s
    remaining = (deadline_utc - datetime.now(UTC)).total_seconds()
    if remaining <= 0:
        raise RuntimeError("deadline UTC passed during runtime video finalization")
    return max(0.1, min(cap_s, remaining))


def validate_runtime_video(
    path: Path,
    resolution: tuple[int, int],
    expected_duration_s: float,
    fps: int,
    deadline_utc: datetime | None = None,
) -> dict[str, Any]:
    """Validate an encoded MP4 with ffprobe or decoded imageio-ffmpeg frames."""
    tolerance_s = max(0.1, 2.0 / fps)
    ffprobe = shutil.which("ffprobe")
    if ffprobe is not None:
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_type,width,height:format=duration", "-of", "json", str(path)],
            check=False, capture_output=True, text=True,
            timeout=_subprocess_timeout(deadline_utc, 30),
        )
        try:
            payload = json.loads(probe.stdout) if probe.returncode == 0 else {}
            streams = payload.get("streams", [])
            duration_s = float(payload.get("format", {}).get("duration", "nan"))
        except (json.JSONDecodeError, TypeError, ValueError):
            streams, duration_s = [], math.nan
        width, height = resolution
        if not streams or streams[0].get("codec_type") != "video" or (
            streams[0].get("width"), streams[0].get("height")
        ) != (width, height) or not math.isfinite(duration_s) or (
            abs(duration_s - expected_duration_s) > tolerance_s
        ):
            raise RuntimeError(f"ffprobe runtime video validation failed: {probe.stderr.strip()}")
        return {"validation_tool": "system_ffprobe", "encoded_duration_s": duration_s,
                "decoded_first_frame": False, "decoded_near_end_frame": False}

    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise RuntimeError("ffprobe is unavailable and imageio_ffmpeg decode validation is unavailable") from error
    expected_bytes = resolution[0] * resolution[1] * 3

    def read_one(*, seek_s: float | None = None) -> tuple[dict[str, Any], bytes]:
        input_params = [] if seek_s is None else ["-ss", f"{seek_s:.9f}"]
        reader = imageio_ffmpeg.read_frames(
            str(path), pix_fmt="rgb24", input_params=input_params,
            output_params=["-frames:v", "1"],
        )
        try:
            metadata = next(reader)
            frame = next(reader)
        except (StopIteration, OSError) as error:
            raise RuntimeError("imageio_ffmpeg could not decode the runtime video") from error
        finally:
            reader.close()
        if len(frame) != expected_bytes:
            raise RuntimeError(
                f"decoded runtime video frame has {len(frame)} bytes, expected {expected_bytes}"
            )
        return metadata, frame

    metadata, _ = read_one()
    source_size = tuple(int(value) for value in metadata.get("source_size", ()))
    duration_s = float(metadata.get("duration", math.nan))
    if source_size != resolution or not math.isfinite(duration_s) or (
        abs(duration_s - expected_duration_s) > tolerance_s
    ):
        raise RuntimeError(
            f"imageio_ffmpeg runtime video metadata validation failed: "
            f"size={source_size}, duration={duration_s}"
        )
    near_end_s = max(0.0, expected_duration_s - max(2.0 / fps, 0.05))
    read_one(seek_s=near_end_s)
    return {"validation_tool": "imageio_ffmpeg.read_frames",
            "encoded_duration_s": duration_s, "decoded_first_frame": True,
            "decoded_near_end_frame": True, "near_end_seek_s": near_end_s}


def define_runtime_camera(stage: Any, camera_path: str) -> Any:
    from pxr import Gf, UsdGeom

    camera = UsdGeom.Camera.Define(stage, camera_path)
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(*RUNTIME_CAMERA_CLIPPING_M))
    return camera


def tabletop_orbit_pose(
    camera_name: str, target_world_m: Sequence[float], shot_step: int
) -> dict[str, Any]:
    """Pose along one orbit shot; a function of the step alone, so render spacing cannot change it."""

    shot = TABLETOP_ORBIT_SHOTS[camera_name]
    fraction = min(max(shot_step, 0) / shot["duration_steps"], 1.0)
    azimuth, elevation, focal_length = (
        start + (end - start) * fraction
        for start, end in (shot["azimuth_deg"], shot["elevation_deg"], shot["focal_length_mm"])
    )
    azimuth, elevation = math.radians(azimuth), math.radians(elevation)
    lookat = np.asarray(target_world_m, dtype=np.float64) + shot["lookat_offset_m"]
    direction = np.asarray((math.cos(elevation) * math.cos(azimuth),
                            math.cos(elevation) * math.sin(azimuth), math.sin(elevation)))
    eye = lookat + shot["distance_m"] * direction
    return {"eye_world_m": tuple(float(value) for value in eye),
            "lookat_world_m": tuple(float(value) for value in lookat),
            "focal_length_mm": float(focal_length)}


def presentation_camera_pose(
    camera_name: str, assembly_goal_world_m: Sequence[float], *, tabletop_floor: bool = False,
    shot_target_world_m: Sequence[float] | None = None, shot_step: int = 0,
) -> dict[str, Any]:
    """Return one presentation pose, shifted with assembly height."""

    goal = np.asarray(assembly_goal_world_m, dtype=np.float64)
    if goal.shape != (3,) or not np.isfinite(goal).all():
        raise ValueError("presentation assembly goal must be a finite three-vector")
    if tabletop_floor and camera_name in TABLETOP_ORBIT_SHOTS:
        target = goal if shot_target_world_m is None else shot_target_world_m
        return tabletop_orbit_pose(camera_name, target, shot_step)
    if camera_name not in PRESENTATION_CAMERAS:
        raise ValueError(f"unknown presentation camera: {camera_name}")
    source = PRESENTATION_CAMERAS[camera_name]
    if tabletop_floor and camera_name == "wide":
        return {"eye_world_m": (2.55, -2.05, 1.85),
                "lookat_world_m": (0.55, -0.32, 0.66), "focal_length_mm": 26.0}
    eye = np.asarray(source["eye_world_m"], dtype=np.float64)
    lookat = np.asarray(source["lookat_world_m"], dtype=np.float64)
    if camera_name == "close":
        delta_xy = goal[:2] - np.asarray((0.4, 0.0))
        eye[:2] += delta_xy
        lookat[:2] += delta_xy
        delta_z = goal[2] - float(source["reference_assembly_z_m"])
        eye[2] += delta_z
        lookat[2] += delta_z
    return {
        "eye_world_m": tuple(float(value) for value in eye),
        "lookat_world_m": tuple(float(value) for value in lookat),
        "focal_length_mm": float(source["focal_length_mm"]),
    }


def presentation_snapshot_measurements(
    snapshot: dict[str, Any], assembly_goal_world_m: Sequence[float]
) -> dict[str, Any]:
    """Read the camera gate from recorded simulator state without changing it."""

    if not isinstance(snapshot, dict):
        raise TypeError("presentation camera requires a controller snapshot")
    order = _json_value(snapshot.get("object_order"))
    if isinstance(order, list) and len(order) == 1 and isinstance(order[0], list):
        order = order[0]
    if order != ["socket", "plug"]:
        raise RuntimeError("presentation camera requires object_order ['socket', 'plug']")
    poses = np.asarray(_json_value(snapshot.get("object_poses_world_wxyz")), dtype=np.float64)
    if poses.shape == (1, 2, 7):
        poses = poses[0]
    if poses.shape != (2, 7) or not np.isfinite(poses).all():
        raise RuntimeError("presentation camera requires finite socket/plug root poses")
    grip = np.asarray(_json_value(snapshot.get("grip_proven")), dtype=bool)
    if grip.shape == (1, 2):
        grip = grip[0]
    if grip.shape != (2,):
        raise RuntimeError("presentation camera requires two measured grip_proven values")
    goal = np.asarray(assembly_goal_world_m, dtype=np.float64)
    if goal.shape != (3,) or not np.isfinite(goal).all():
        raise ValueError("presentation assembly goal must be a finite three-vector")
    phase_code = int(_env_scalar(snapshot.get("phase")))
    names = _json_value(snapshot.get("phase_name_by_code", {}))
    phase_name = str(names.get(str(phase_code), names.get(phase_code, "unknown"))).lower()
    socket, plug = poses[0, :3], poses[1, :3]
    midpoint = (socket + plug) * 0.5
    ee_poses = snapshot.get("ee_poses_world_wxyz")
    right_wrist_to_plug = None
    if ee_poses is not None:
        wrists = np.asarray(_json_value(ee_poses), dtype=np.float64).reshape(2, 7)
        right_wrist_to_plug = float(np.linalg.norm(wrists[1, :3] - plug))
    return {
        "phase_code": phase_code,
        "phase_name": phase_name,
        "grip_proven_both": bool(np.all(grip)),
        "object_root_distance_m": float(np.linalg.norm(socket - plug)),
        "object_midpoint_world_m": midpoint.tolist(),
        "midpoint_to_assembly_goal_m": float(np.linalg.norm(midpoint - goal)),
        "socket_world_m": socket.tolist(),
        "plug_world_m": plug.tolist(),
        "right_wrist_to_plug_m": right_wrist_to_plug,
    }


class PresentationCameraSelector:
    """Three-capture entry gate with a wider return hysteresis, plus optional grasp shots."""

    def __init__(self, *, grasp_shots: bool = False) -> None:
        self.camera_name = "wide"
        self.eligible_capture_streak = 0
        self.cut_count = 0
        self.grasp_shots = grasp_shots
        self.grasp_shots_done = False
        self.shot_target_world_m: list[float] | None = None

    def _follow_grasp(self, measurement: dict[str, Any]) -> None:
        """Right hand closing on the plug, then the left hand carrying the adapter off the bench."""

        if self.camera_name == "wide":
            wrist = measurement["right_wrist_to_plug_m"]
            if (not self.grasp_shots_done and wrist is not None
                    and wrist <= TABLETOP_GRASP_GATE["enter_wrist_to_plug_m"]
                    and measurement["phase_name"] in {"pregrasp", "close"}):
                self.camera_name = "grasp_plug"
                self.shot_target_world_m = measurement["plug_world_m"]
        elif measurement["phase_name"] == "abort":
            self.camera_name = "wide"
            self.grasp_shots_done = True
        elif self.camera_name == "grasp_plug":
            if measurement["phase_name"] in {"check_lift", "align", "insert"}:
                self.camera_name = "grasp_socket"
                self.shot_target_world_m = measurement["socket_world_m"]
        elif (self.camera_name == "grasp_socket"
              and measurement["socket_world_m"][2] - self.shot_target_world_m[2]
              >= TABLETOP_GRASP_GATE["leave_socket_lift_m"]):
            self.camera_name = "wide"
            self.grasp_shots_done = True

    def observe(
        self, snapshot: dict[str, Any] | None, assembly_goal_world_m: Sequence[float]
    ) -> dict[str, Any]:
        if snapshot is None:
            return {
                "camera_name": self.camera_name,
                "eligible_capture": False,
                "eligible_capture_streak": self.eligible_capture_streak,
                "camera_changed": False,
                "measurement": None,
            }
        measurement = presentation_snapshot_measurements(snapshot, assembly_goal_world_m)
        previous = self.camera_name
        if self.grasp_shots and self.camera_name != "close":
            self._follow_grasp(measurement)
        if self.camera_name == "close":
            if (
                measurement["phase_name"] == "abort"
                or measurement["object_root_distance_m"]
                >= PRESENTATION_GATE["return_distance_m"]
            ):
                self.camera_name = "wide"
                self.eligible_capture_streak = 0
        else:
            eligible = (
                measurement["phase_name"] in {"align", "insert"}
                and measurement["grip_proven_both"]
                and measurement["object_root_distance_m"]
                <= PRESENTATION_GATE["enter_distance_m"]
                and measurement["midpoint_to_assembly_goal_m"]
                <= PRESENTATION_GATE["enter_midpoint_distance_m"]
            )
            self.eligible_capture_streak = (
                self.eligible_capture_streak + 1 if eligible else 0
            )
            if (
                self.eligible_capture_streak
                >= PRESENTATION_GATE["enter_consecutive_captures"]
            ):
                self.camera_name = "close"
        changed = self.camera_name != previous
        if changed:
            self.cut_count += 1
        return {
            "camera_name": self.camera_name,
            "eligible_capture": bool(
                measurement["phase_name"] in {"align", "insert"}
                and measurement["grip_proven_both"]
                and measurement["object_root_distance_m"]
                <= PRESENTATION_GATE["enter_distance_m"]
                and measurement["midpoint_to_assembly_goal_m"]
                <= PRESENTATION_GATE["enter_midpoint_distance_m"]
            ),
            "eligible_capture_streak": self.eligible_capture_streak,
            "camera_changed": changed,
            "shot_target_world_m": self.shot_target_world_m,
            "measurement": measurement,
        }


def assert_ground_protected_unchanged(
    before: dict[str, Any], after: dict[str, Any]
) -> None:
    """Fail closed if a presentation-only ground edit changes protected state."""

    if before != after:
        raise RuntimeError("presentation ground edit changed collider, purpose, or physics binding")


def _ground_protected_fingerprint(stage: Any, ground_root_path: str) -> dict[str, Any]:
    from pxr import Usd, UsdGeom, UsdPhysics

    root = stage.GetPrimAtPath(ground_root_path)
    if not root.IsValid():
        raise RuntimeError(f"presentation ground root is unavailable: {ground_root_path}")
    collisions = []
    purposes = []
    physics_bindings = []
    for prim in Usd.PrimRange(root):
        path = str(prim.GetPath())
        imageable = UsdGeom.Imageable(prim)
        if imageable:
            purposes.append(
                {
                    "path": path,
                    "purpose": str(imageable.GetPurposeAttr().Get() or "default"),
                }
            )
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            collisions.append(
                {
                    "path": path,
                    "type": prim.GetTypeName(),
                    "collision_enabled": True if enabled is None else bool(enabled),
                }
            )
        relation = prim.GetRelationship("material:binding:physics")
        if relation and relation.IsValid():
            physics_bindings.append(
                {
                    "path": path,
                    "targets": [str(target) for target in relation.GetTargets()],
                }
            )
    if not collisions:
        raise RuntimeError("presentation ground has no collision prim to protect")
    return {
        "collision_prims": sorted(collisions, key=lambda value: value["path"]),
        "purpose_attributes": sorted(purposes, key=lambda value: value["path"]),
        "physics_material_bindings": sorted(
            physics_bindings, key=lambda value: value["path"]
        ),
    }


def apply_presentation_ground_material(stage: Any) -> dict[str, Any]:
    """Replace only the visible ground material and verify physics state."""

    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    root_path = PRESENTATION_GROUND["root_path"]
    material_path = PRESENTATION_GROUND["material_path"]
    if stage.GetPrimAtPath(material_path).IsValid():
        raise RuntimeError(f"presentation ground material already exists: {material_path}")
    before = _ground_protected_fingerprint(stage, root_path)
    root = stage.GetPrimAtPath(root_path)
    visual_prims = []
    for prim in Usd.PrimRange(root):
        gprim = UsdGeom.Gprim(prim)
        if not gprim:
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        visual_prims.append(prim)
    if not visual_prims:
        raise RuntimeError("presentation ground has no visible Gprim for the slate material")
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*PRESENTATION_GROUND["rgb"])
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
        float(PRESENTATION_GROUND["roughness"])
    )
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for prim in visual_prims:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    if material.GetPrim().HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError("presentation visual material unexpectedly has collision API")
    expected_target = material.GetPath()
    for prim in visual_prims:
        relation = prim.GetRelationship("material:binding")
        if not relation or relation.GetTargets() != [expected_target]:
            raise RuntimeError(f"presentation ground material binding failed: {prim.GetPath()}")
    after = _ground_protected_fingerprint(stage, root_path)
    assert_ground_protected_unchanged(before, after)

    def digest(value: dict[str, Any]) -> str:
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    return {
        "visual_only": True,
        "ground_root_path": root_path,
        "material_path": material_path,
        "bound_visual_prim_paths": [str(prim.GetPath()) for prim in visual_prims],
        "rgb": list(PRESENTATION_GROUND["rgb"]),
        "roughness": PRESENTATION_GROUND["roughness"],
        "grid_material_replaced": True,
        "protected_fingerprint_before_sha256": digest(before),
        "protected_fingerprint_after_sha256": digest(after),
        "protected_fingerprint_equal": True,
        "collision_or_physics_material_changed": False,
    }


class TerminalFrameCaptureHook:
    """Capture one terminal snapshot inside `_get_dones`, before auto-reset."""

    def __init__(self, env: Any, recorder: Any, original_get_dones: Any) -> None:
        num_envs = getattr(env, "num_envs", None)
        if num_envs is None:
            num_envs = env.cfg.scene.num_envs
        num_envs = int(num_envs)
        if num_envs != 1:
            raise ValueError("terminal frame capture requires exactly one environment")
        self.env = env
        self.recorder = recorder
        self.original_get_dones = original_get_dones
        self.control_step: int | None = None
        self.captured_control_steps: list[int] = []

    @property
    def terminal_frame_captured(self) -> bool:
        return bool(self.captured_control_steps)

    def wrapped_get_dones(self):
        result = self.original_get_dones()
        if not isinstance(result, tuple) or len(result) != 2:
            raise RuntimeError("terminal frame hook requires terminated/truncated tensors")
        terminated, truncated = result
        done = np.asarray(_json_value(terminated), dtype=bool) | np.asarray(
            _json_value(truncated), dtype=bool
        )
        if bool(np.any(done)):
            if self.control_step is None:
                raise RuntimeError("terminal frame hook has no current control step")
            snapshot = getattr(self.env, "extras", {}).get("terminal_snapshot")
            if not isinstance(snapshot, dict) or not _single_true(
                snapshot.get("terminal_mask")
            ):
                raise RuntimeError("done state omitted a valid terminal_snapshot")
            if self.control_step not in self.captured_control_steps:
                self.recorder.capture(self.control_step, snapshot)
                self.captured_control_steps.append(self.control_step)
        return result


@contextmanager
def terminal_frame_capture(env: Any, recorder: Any):
    """Install and exactly restore the per-instance pre-reset capture hook."""

    had_instance_attribute = "_get_dones" in env.__dict__
    previous_instance_attribute = env.__dict__.get("_get_dones")
    original_get_dones = env._get_dones
    hook = TerminalFrameCaptureHook(env, recorder, original_get_dones)
    env._get_dones = hook.wrapped_get_dones
    try:
        yield hook
    finally:
        if had_instance_attribute:
            env._get_dones = previous_instance_attribute
        else:
            env.__dict__.pop("_get_dones", None)


class RuntimeVideoRecorder:
    """Render-only RGB capture; no writer hooks or physics stepping."""

    def __init__(self, env: Any, output_dir: Path, resolution: tuple[int, int], fps: int,
                 deadline_utc: datetime | None = None, *, presentation: bool = False,
                 assembly_goal_world_m: Sequence[float] | None = None):
        import omni.replicator.core as rep
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import Gf, UsdGeom

        self.env, self.output_dir, self.resolution, self.fps = env, output_dir, resolution, fps
        self.deadline_utc = deadline_utc
        self.presentation = bool(presentation)
        if self.presentation and assembly_goal_world_m is None:
            raise ValueError("presentation recording requires an assembly goal")
        self.assembly_goal_world_m = (
            None
            if assembly_goal_world_m is None
            else tuple(float(value) for value in assembly_goal_world_m)
        )
        self.camera_selector = (
            PresentationCameraSelector(grasp_shots=self._tabletop_floor()) if self.presentation else None
        )
        self._shot_target_world_m: list[float] | None = None
        self._shot_first_step = 0
        self._shot_step = 0
        self.camera_name = "wide" if self.presentation else "diagnostic"
        self.frames_dir = output_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=False)
        self.timeline_path = output_dir / "timeline.jsonl"
        self.timeline = self.timeline_path.open("x", encoding="utf-8")
        self.video_path = output_dir / "rollout.mp4"
        self.frame_records: list[dict[str, Any]] = []
        self._closed = False
        rep.orchestrator.set_capture_on_play(False)
        stage = get_current_stage()
        self.ground_report = (
            apply_presentation_ground_material(stage) if self.presentation else None
        )
        if self.presentation and hasattr(env, "height_scene_report"):
            self._apply_height_look(stage)
        camera_path = "/World/BaselineRuntimeCamera"
        camera = define_runtime_camera(stage, camera_path)
        self._camera_focal_length = camera.CreateFocalLengthAttr()
        self._camera_transform = camera.AddTransformOp()
        self._Gf = Gf
        self._set_camera(self.camera_name)
        self.render_product = rep.create.render_product(camera_path, resolution)
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.annotator.attach([self.render_product])

    def _apply_height_look(self, stage: Any) -> None:
        from .presentation_look import apply_studio_light, show_cable_tube, show_plain_bench

        report = self.env.height_scene_report()
        env_root = report["env_root"]
        look = {
            "bench": show_plain_bench(stage, f"{env_root}/HeightFixtures/SimReadyBench",
                                      report["bench_collision_min_world_m"],
                                      report["bench_collision_max_world_m"]),
            "cable": show_cable_tube(stage, f"{env_root}/PhysicalCable/Links"),
            "light": apply_studio_light(stage),
        }
        (self.output_dir / "presentation-look.json").write_text(
            json.dumps(look, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def _camera_pose(self, camera_name: str) -> dict[str, Any]:
        if camera_name == "diagnostic":
            return {
                "eye_world_m": tuple(VIDEO_CAMERA["eye_world_m"]),
                "lookat_world_m": tuple(VIDEO_CAMERA["lookat_world_m"]),
                "focal_length_mm": float(VIDEO_CAMERA["focal_length_mm"]),
            }
        return presentation_camera_pose(
            camera_name, self.assembly_goal_world_m, tabletop_floor=self._tabletop_floor(),
            shot_target_world_m=getattr(self, "_shot_target_world_m", None),
            shot_step=getattr(self, "_shot_step", 0),
        )

    def _tabletop_floor(self) -> bool:
        task = getattr(getattr(getattr(self, "env", None), "cfg", None), "rj45_task", {})
        return task.get("height_runtime_overlay", {}).get("scene_mode") == "common_tabletop_floor_cable"

    def _set_camera(self, camera_name: str) -> None:
        pose = self._camera_pose(camera_name)
        eye = self._Gf.Vec3d(*pose["eye_world_m"])
        lookat = self._Gf.Vec3d(*pose["lookat_world_m"])
        matrix = self._Gf.Matrix4d().SetLookAt(
            eye, lookat, self._Gf.Vec3d(0, 0, 1)
        ).GetInverse()
        self._camera_transform.Set(matrix)
        self._camera_focal_length.Set(float(pose["focal_length_mm"]))
        self.camera_name = camera_name

    def capture(self, control_step: int, snapshot: dict[str, Any] | None) -> None:
        from PIL import Image

        camera_gate = None
        if self.camera_selector is not None:
            camera_gate = self.camera_selector.observe(
                snapshot, self.assembly_goal_world_m
            )
            if camera_gate["camera_changed"]:
                self._shot_first_step = control_step
                self._shot_target_world_m = (
                    None if camera_gate["camera_name"] == "close" else camera_gate["shot_target_world_m"]
                )
            self._shot_step = control_step - self._shot_first_step
            if camera_gate["camera_changed"] or self.camera_name in TABLETOP_ORBIT_SHOTS:
                self._set_camera(camera_gate["camera_name"])
        # The renderer accumulates over time, so a cut needs extra passes to drop the previous view.
        cut = camera_gate is not None and camera_gate["camera_changed"]
        warmup = 16 if not self.frame_records else 8 if cut else 1
        for _ in range(warmup):
            self.env.sim.render()
        rgb = np.asarray(self.annotator.get_data())
        width, height = self.resolution
        if rgb.dtype != np.uint8 or rgb.shape not in {(height, width, 3), (height, width, 4)}:
            raise RuntimeError(f"invalid runtime RGB annotator buffer: {rgb.shape}, {rgb.dtype}")
        if float(rgb[:, :, :3].std()) < 1.0:
            raise RuntimeError("runtime RGB annotator returned an empty or nearly uniform frame")
        index = len(self.frame_records)
        path = self.frames_dir / f"frame-{index:06d}.png"
        Image.fromarray(rgb[:, :, :3]).save(path)
        if snapshot is None:
            phase_code = int(_env_scalar(self.env._phase))
            phase_name, timestamp = "pregrasp", 0.0
        else:
            phase_code = int(_env_scalar(snapshot["phase"]))
            names = _json_value(snapshot.get("phase_name_by_code", {}))
            phase_name = names.get(str(phase_code), names.get(phase_code, "unknown"))
            timestamp = _env_scalar(snapshot.get("timestamp_s", [None]))
        camera_pose = self._camera_pose(self.camera_name)
        record = {"frame_index": index, "control_step": control_step, "timestamp_s": timestamp,
                  "phase_code": phase_code, "phase_name": phase_name, "path": str(path),
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "focal_length_mm": float(camera_pose["focal_length_mm"])}
        if self.presentation:
            record.update({
                "camera_name": self.camera_name,
                "camera_eye_world_m": list(camera_pose["eye_world_m"]),
                "camera_lookat_world_m": list(camera_pose["lookat_world_m"]),
                "presentation_gate": camera_gate,
            })
        _write_jsonl_record(self.timeline, record)
        self.frame_records.append(record)

    def phase_changed(self, snapshot: dict[str, Any]) -> bool:
        phase_code = int(_env_scalar(snapshot["phase"]))
        return not self.frame_records or phase_code != self.frame_records[-1]["phase_code"]

    def finalize(self) -> dict[str, Any]:
        if not self.frame_records:
            raise RuntimeError("runtime video has no frames")
        self.timeline.close()
        concat_path = self.output_dir / "frames.ffconcat"
        expected_duration_s = write_timed_ffconcat(concat_path, self.frame_records, self.fps)
        ffmpeg, ffmpeg_source = resolve_ffmpeg_executable()
        quality = ["-crf", "16", "-preset", "slow"] if self.presentation else []
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                   "-i", str(concat_path), "-vf", f"fps={self.fps}", "-c:v", "libx264", *quality,
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.video_path)]
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True,
            timeout=_subprocess_timeout(self.deadline_utc, 1500 if self.presentation else 180),
        )
        if completed.returncode != 0 or not self.video_path.is_file() or self.video_path.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg runtime video validation failed: {completed.stderr.strip()}")
        validation = validate_runtime_video(
            self.video_path, self.resolution, expected_duration_s, self.fps, self.deadline_utc
        )
        try:
            self.annotator.detach()
        finally:
            self.render_product.destroy()
            self._closed = True
        camera_report = (
            VIDEO_CAMERA
            if not self.presentation
            else {
                "mode": ("presentation_orbit_shots" if self.camera_selector.grasp_shots
                         else "presentation_two_view_hard_cut"),
                "wide": self._camera_pose("wide"),
                "close": self._camera_pose("close"),
                "gate": PRESENTATION_GATE,
                "orbit_shots": TABLETOP_ORBIT_SHOTS if self.camera_selector.grasp_shots else None,
                "grasp_gate": TABLETOP_GRASP_GATE if self.camera_selector.grasp_shots else None,
                "cut_count": self.camera_selector.cut_count,
                "final_camera_name": self.camera_name,
            }
        )
        return {"validated": True, "path": str(self.video_path),
                "sha256": hashlib.sha256(self.video_path.read_bytes()).hexdigest(),
                "frame_count": len(self.frame_records),
                "resolution": list(self.resolution), "fps": self.fps, "camera": camera_report,
                "presentation_mode": self.presentation,
                "presentation_ground": self.ground_report,
                "sim_timeline_duration_s": expected_duration_s,
                "encoder_tool": ffmpeg_source,
                **validation,
                "timing": "simulator timestamps resampled to fixed output fps with last-state holds",
                "timeline": str(self.timeline_path), "capture_method": "CPU RGB annotator after render-only updates",
                "capture_physics_steps": 0, "capture_on_play": False}

    def close(self) -> None:
        if not self.timeline.closed:
            self.timeline.close()
        if not self._closed:
            try:
                self.annotator.detach()
            finally:
                self.render_product.destroy()
            self._closed = True


def verify_source_unchanged(assets_before, assets_after, task_before, task_after) -> None:
    if assets_before != assets_after:
        raise RuntimeError("frozen source assets changed during rollout")
    if task_before != task_after:
        raise RuntimeError("frozen rj45 task config changed during rollout")


def write_link_reset_state(view, transforms, velocities, indices) -> None:
    """Write cable link state using the Isaac 5.1 required index arguments."""
    view.set_transforms(transforms, indices)
    view.set_velocities(velocities, indices)


def runtime_cable_configuration(task: dict[str, Any], env_root: str) -> tuple[PhysicalCableConfig, tuple[float, ...]]:
    """Use the selected task's physical model for authoring and episode reset."""
    overlay = task.get("height_runtime_overlay", {})
    model = dict(overlay.get("cable_model") or {})
    model.update(prim_path=f"{env_root}/PhysicalCable", plug_prim_path=f"{env_root}/Plug",
                 table_top_z_m=float(task["table"]["top_height_m"]))
    anchor = tuple(float(value) for value in overlay.get("plug_local_cable_anchor_m", PLUG_LOCAL_CABLE_ANCHOR_M))
    if len(anchor) != 3 or not np.isfinite(anchor).all():
        raise ValueError("physical cable anchor must be a finite three-vector")
    return PhysicalCableConfig(**model), anchor


def floor_contact_measurement(view: Any, physics_dt_s: float) -> dict[str, Any]:
    """Summarize measured PhysX normal forces filtered to ground colliders."""
    value = view.get_contact_force_matrix(dt=physics_dt_s)
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    forces = np.asarray(value)
    if forces.ndim != 3 or forces.shape[-1] != 3 or not np.isfinite(forces).all():
        raise RuntimeError("invalid cable floor-contact force tensor")
    per_link = np.linalg.norm(forces, axis=-1).sum(axis=1)
    return {"floor_contact_source": "physx_ground_filtered_normal_forces",
            "floor_contact_link_count": int(np.count_nonzero(per_link > 1e-6)),
            "floor_contact_total_normal_force_n": float(per_link.sum()),
            "floor_contact_max_link_normal_force_n": float(per_link.max(initial=0.0))}


def make_physical_cable_baseline_env_type(base_cls: type, task: dict[str, Any]) -> type:
    if not isinstance(base_cls, type) or task.get("task_id") != "rj45-v1":
        raise ValueError("physical cable baseline requires an environment type and rj45-v1")
    import torch
    from isaacsim.core.utils.stage import get_current_stage
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    class PhysicalCableBaselineEnv(base_cls):
        def _setup_scene(self) -> None:
            super()._setup_scene()
            if int(self.cfg.scene.num_envs) != 1 or len(self.scene.env_prim_paths) != 1:
                raise ValueError("physical cable baseline requires exactly one environment")
            stage = get_current_stage()
            env_root = self.scene.env_prim_paths[0]
            plug_path = f"{env_root}/Plug"
            plug = stage.GetPrimAtPath(plug_path)
            if not plug.IsValid() or not plug.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError("plug rigid body is unavailable before first reset")
            matrix = UsdGeom.Xformable(plug).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            config, local_anchor = runtime_cable_configuration(task, env_root)
            anchor = matrix.Transform(Gf.Vec3d(*local_anchor))
            direction = matrix.TransformDir(Gf.Vec3d(0.0, -1.0, 0.0)).GetNormalized()
            layout_factory = getattr(self, "height_cable_initial_boundaries", None)
            boundaries = None if layout_factory is None else layout_factory(tuple(anchor), tuple(direction), config)
            self._physical_cable = author_physical_cable(
                stage, plug_path, tuple(anchor), tuple(direction), config,
                plug_local_anchor=local_anchor,
                boundaries=boundaries,
            )
            for link in self._physical_cable.link_paths:
                UsdGeom.Gprim(stage.GetPrimAtPath(link + "/Collider")).CreateDisplayColorAttr().Set(
                    [Gf.Vec3f(0.95, 0.32, 0.06)]
                )
            self._cable_authored_plug_position = np.asarray(matrix.ExtractTranslation(), dtype=np.float32)
            self._cable_authored_before_first_reset = True
            ground = stage.GetPrimAtPath("/World/Ground")
            self._cable_ground_colliders = [str(prim.GetPath()) for prim in Usd.PrimRange(ground)
                if prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False]
            if not self._cable_ground_colliders:
                raise RuntimeError("physical cable requires resolved ground colliders")

        def __init__(self, cfg, render_mode=None, **kwargs):
            super().__init__(cfg, render_mode, **kwargs)
            view = self.sim.physics_sim_view
            if view is None or not view.is_valid:
                raise RuntimeError("first reset did not provide a valid physics tensor view")
            self._physical_cable.bind_simulation(simulation_view=view)
            self._cable_link_view = view.create_rigid_body_view(self._physical_cable.link_paths)
            assert_view_paths(self._cable_link_view, self._physical_cable.link_paths)
            self._cable_floor_contact_view = view.create_rigid_contact_view(
                self._physical_cable.config.prim_path + "/Links/link_*",
                filter_patterns=self._cable_ground_colliders,
            )
            if self._cable_floor_contact_view.sensor_count != len(self._physical_cable.link_paths):
                raise RuntimeError("cable ground contact sensors do not match authored links")
            fixture_filters = getattr(self, "_extra_forbidden_static_filters", tuple)()
            self._cable_table_contact_view = None if not fixture_filters else view.create_rigid_contact_view(
                self._physical_cable.config.prim_path + "/Links/link_*",
                filter_patterns=list(fixture_filters),
            )
            self._cable_reset_transforms = torch.as_tensor(
                link_reset_transforms_xyzw(self._physical_cable.boundaries), device=self.device
            )
            self._cable_link_indices = torch.arange(
                len(self._physical_cable.link_paths), device=self.device, dtype=torch.int32
            )
            plug_quaternion_wxyz = task["plug"]["initial_orientation_wxyz"]
            self._cable_reset_plug_quaternion_xyzw = torch.tensor(
                (*plug_quaternion_wxyz[1:], plug_quaternion_wxyz[0]), device=self.device
            )
            self._cable_authored_plug_position = torch.as_tensor(
                self._cable_authored_plug_position, device=self.device
            )
            self._cable_reset_count = 0
            self._terminal_cable_measurement = None

        def _reset_cable_links(self) -> None:
            plug_transform = self.plug.root_physx_view.get_transforms()[0]
            if not torch.isfinite(plug_transform).all():
                raise RuntimeError("plug reset transform is non-finite")
            if not torch.allclose(
                plug_transform[3:], self._cable_reset_plug_quaternion_xyzw, atol=1e-6, rtol=0
            ):
                raise RuntimeError("nominal cable reset does not support plug orientation variation")
            if self._physical_cable.config.articulated:
                # Links stay at their authored pose; a rigid-body view cannot write them.
                self._cable_reset_count += 1
                return
            transforms = self._cable_reset_transforms.clone()
            transforms[:, :3] += plug_transform[:3] - self._cable_authored_plug_position
            write_link_reset_state(
                self._cable_link_view,
                transforms,
                torch.zeros((len(self._physical_cable.link_paths), 6), device=self.device),
                self._cable_link_indices,
            )
            self._cable_reset_count += 1

        def _reset_idx(self, env_ids=None) -> None:
            super()._reset_idx(env_ids)
            if hasattr(self, "_cable_link_view"):
                self._reset_cable_links()

        def _get_dones(self):
            terminated, truncated = super()._get_dones()
            if bool(torch.any(terminated | truncated).item()):
                measurement = self.physical_cable_measurement()
                self._terminal_cable_measurement = measurement
                snapshot = self.extras.get("terminal_snapshot")
                if isinstance(snapshot, dict):
                    snapshot["physical_cable"] = measurement
            return terminated, truncated

        def physical_cable_measurement(self) -> dict[str, Any]:
            dt = float(self.cfg.sim.dt)
            floor = floor_contact_measurement(self._cable_floor_contact_view, dt)
            table = (None if self._cable_table_contact_view is None
                     else floor_contact_measurement(self._cable_table_contact_view, dt))
            return {**self._physical_cable.measure(), **floor,
                    **({} if table is None else {
                        "table_contact_link_count": table["floor_contact_link_count"],
                        "table_contact_total_normal_force_n": table["floor_contact_total_normal_force_n"],
                    })}

        def physical_cable_report(self) -> dict[str, Any]:
            return {**self._physical_cable.describe(), "condition": CONDITION,
                    "authored_before_first_reset": self._cable_authored_before_first_reset,
                    "episode_reset_supported": not self._physical_cable.config.articulated,
                    "reset_count": self._cable_reset_count,
                    "floor_contact_filter_paths": self._cable_ground_colliders,
                    "terminal_measurement": self._terminal_cable_measurement}

    PhysicalCableBaselineEnv.__name__ = f"PhysicalCableBaseline{base_cls.__name__}"
    PhysicalCableBaselineEnv.__qualname__ = PhysicalCableBaselineEnv.__name__
    return PhysicalCableBaselineEnv


def _run(args, source_root: Path, task_path: Path, task: dict[str, Any]) -> int:
    import torch
    source_src = source_root / "src"
    sys.path.insert(0, str(source_src))
    from rby1_assembly.experiment_contracts import apply_runtime_timing
    from rby1_assembly.isaac_env import Rby1AssemblyEnvCfg
    from rby1_assembly.rj45_env import configure_rj45_task, load_rj45_task

    assets = resolve_assets(source_root)
    before = source_snapshot(assets)
    task_sha256_before = hashlib.sha256(task_path.read_bytes()).hexdigest()
    loaded = load_rj45_task(task_path)
    if loaded.get("_config_sha256") != task_sha256_before:
        raise RuntimeError("rj45 task hash changed before runtime")
    cfg = Rby1AssemblyEnvCfg()
    apply_runtime_timing(cfg, json.loads((source_root / "configs/runtime.json").read_text()))
    cfg.seed, cfg.scene.num_envs, cfg.sim.device = int(task["data"]["train_seed"]), 1, args.device
    cfg.render_background = False
    if args.record_video:
        cfg.sim.render_interval = int(cfg.decimation)
    configured_type = configure_rj45_task(cfg, loaded, source_root)
    env_type = (make_physical_cable_baseline_env_type(configured_type, loaded)
                if args.cable_mode == "physical" else configured_type)
    env = env_type(cfg)
    dt = float(cfg.sim.dt * cfg.decimation)
    maximum = args.max_control_steps or math.ceil(float(task["evaluation"]["timeout_s"]) / dt)
    actual_steps, last_snapshot, terminal, completed = 0, None, None, False
    terminal_observed = False
    initial, initial_object_poses = None, None
    max_speed = max_gap = None
    video_recorder = None
    video_report = None
    terminal_capture_hook = None
    thresholds = {"forbidden_contact_force_n": float(cfg.forbidden_contact_force_n),
                  "hard_contact_force_n": float(cfg.hard_contact_force_n)}
    try:
        env.reset()
        if args.cable_mode == "physical":
            initial = env.physical_cable_measurement()
            max_speed, max_gap = 0.0, 0.0
        initial_object_poses = torch.stack((
            torch.cat((env.socket.data.root_pos_w, env.socket.data.root_quat_w), dim=1),
            torch.cat((env.plug.data.root_pos_w, env.plug.data.root_quat_w), dim=1),
        ), dim=1).clone()
        if args.record_video:
            video_recorder = RuntimeVideoRecorder(
                env, args.output_dir / "video", VIDEO_RESOLUTIONS[args.video_resolution], args.video_fps,
                args.deadline_utc,
                presentation=args.video_presentation,
                assembly_goal_world_m=(
                    tuple(env.cfg.assembly_socket_goal_m)
                    if args.video_presentation
                    else None
                ),
            )
            video_recorder.capture(0, None)
        with ExitStack() as stack:
            controller_samples = stack.enter_context(
                (args.output_dir / "controller-samples.jsonl").open("x", encoding="utf-8")
            )
            cable_samples = (stack.enter_context(
                (args.output_dir / "cable-samples.jsonl").open("x", encoding="utf-8")
            ) if args.cable_mode == "physical" else None)
            if video_recorder is not None:
                terminal_capture_hook = stack.enter_context(
                    terminal_frame_capture(env, video_recorder)
                )
            for step in range(1, maximum + 1):
                if not _deadline_ok(args.deadline_utc):
                    raise RuntimeError("deadline UTC passed during nominal rollout")
                actions = torch.zeros((1, int(cfg.action_space)), device=env.device)
                if terminal_capture_hook is not None:
                    terminal_capture_hook.control_step = step
                _, _, terminated, truncated, extras = env.step(actions)
                actual_steps, last_snapshot = step, extras.get("terminal_snapshot")
                if not isinstance(last_snapshot, dict):
                    raise TypeError("frozen controller did not provide terminal_snapshot telemetry")
                done = bool(torch.all(terminated | truncated).item())
                if done:
                    terminal_observed = True
                    terminal = last_snapshot
                if step % args.sample_every == 0 or bool(torch.any(terminated | truncated).item()):
                    _write_jsonl_record(
                        controller_samples,
                        controller_sample_from_snapshot(last_snapshot, step, thresholds),
                    )
                    if cable_samples is not None:
                        measurement = (last_snapshot.get("physical_cable")
                                       if "physical_cable" in last_snapshot
                                       else env.physical_cable_measurement())
                        max_speed = max(float(max_speed), float(measurement["max_linear_speed_m_s"]))
                        max_gap = max(float(max_gap), float(measurement["max_joint_anchor_gap_m"]))
                        _write_jsonl_record(cable_samples, {"control_step": step, **measurement})
                if video_recorder is not None and not done and (
                    step % args.render_every == 0 or video_recorder.phase_changed(last_snapshot)
                ):
                    video_recorder.capture(step, last_snapshot)
                if done:
                    completed = independent_success_from_snapshot(terminal or {})
                    break
        if video_recorder is not None:
            if terminal_observed and (
                terminal_capture_hook is None
                or not terminal_capture_hook.terminal_frame_captured
            ):
                raise RuntimeError("terminal state was observed without a pre-reset video frame")
            video_report = video_recorder.finalize()
            video_report.update({
                "render_every_control_steps": args.render_every,
                "control_dt_s": dt,
                "phase_change_frames": True,
                "first_frame_after_reset_before_control": True,
                "terminal_frame_captured": (
                    terminal_capture_hook.terminal_frame_captured
                    if terminal_observed and terminal_capture_hook is not None
                    else None
                ),
                "terminal_frame_control_steps": (
                    terminal_capture_hook.captured_control_steps
                    if terminal_capture_hook is not None
                    else []
                ),
                "terminal_frame_note": (None if not terminal_observed else
                    "captured inside _get_dones after terminal snapshot creation and before DirectRLEnv auto-reset"),
                "camera_switch_changes_physics_or_control": False,
                "camera_gate_is_success_evaluator": False,
            })
        after = source_snapshot(assets)
        task_sha256_after = hashlib.sha256(task_path.read_bytes()).hexdigest()
        verify_source_unchanged(before, after, task_sha256_before, task_sha256_after)
        limitations = [
            "nominal source height with seeded bounded reset-position perturbation",
            "height-varying reachability and torso waypoints are not executed",
            "not a trained-policy evaluation",
        ]
        limitations.append(
            "cable parameters are uncalibrated simulation assumptions"
            if args.cable_mode == "physical"
            else "no physical cable was authored; this is a controller-only comparison"
        )
        if args.video_presentation:
            limitations.append(
                "presentation camera cuts are not success evidence"
            )
        report = {
            "schema_version": 1,
            "artifact_type": (ARTIFACT_TYPE if args.cable_mode == "physical" else NO_CABLE_ARTIFACT_TYPE),
            "condition": CONDITION,
            "runtime_validated": actual_steps > 0,
            "controller": "frozen_scripted_reference_controller_with_zero_residual_action",
            "training_executed": False, "policy_checkpoint_loaded": False,
            "num_envs": 1, "seed": int(task["data"]["train_seed"]),
            "seed_source": "configs/tasks/rj45-v1.json:data.train_seed",
            "reset_position_noise_m": task["reset"]["position_noise_m"],
            "initial_object_order": ["socket", "plug"],
            "initial_object_poses_world_wxyz": initial_object_poses,
            "height_variation_executed": False,
            "terminal_observed": terminal_observed,
            "nominal_controller_task_success": completed,
            "full_height_varying_task_success": None,
            "actual_control_steps": actual_steps, "maximum_control_steps": maximum, "control_dt_s": dt,
            "contact_thresholds_n": thresholds,
            "contact_threshold_sources": {
                "forbidden_contact_force_n": "Rby1AssemblyEnvCfg.forbidden_contact_force_n",
                "hard_contact_force_n": "configs/tasks/rj45-v1.json:evaluation.max_contact_force_n",
            },
            "contact_force_sources": {
                "forbidden_contact": (None if not isinstance(last_snapshot, dict)
                                      else last_snapshot.get("forbidden_contact_load_source")),
                "hard_contact": "max_grip_or_plug_socket_contact_load",
            },
            "terminal_snapshot": terminal if isinstance(terminal, dict) else None,
            "terminal_evaluation": None if not isinstance(terminal, dict) else {
                "terminal_mask": terminal.get("terminal_mask"),
                "valid": terminal.get("independent_eval_valid"),
                "success": terminal.get("independent_eval_success"),
                "termination_reason_code": terminal.get("termination_reason_code"),
                "termination_reason_by_code": terminal.get("termination_reason_by_code"),
                "measurements": terminal.get("evaluation"),
            },
            "cable_mode": args.cable_mode,
            "physical_cable": (None if args.cable_mode == "none" else {
                **env.physical_cable_report(), "initial_measurement": initial,
                "sampled_max_linear_speed_m_s": max_speed,
                "sampled_max_joint_anchor_gap_m": max_gap,
            }),
            "video": video_report,
            "source": {"root": str(source_root), "task_config": str(task_path),
                       "task_config_sha256_before": task_sha256_before,
                       "task_config_sha256_after": task_sha256_after,
                       "asset_hashes_before": before, "asset_hashes_after": after,
                       "immutable": before == after and task_sha256_before == task_sha256_after},
            "limitations": limitations,
        }
        _write_json(args.output_dir / "report.json", report)
        return 2 if args.require_success and not completed else 0
    finally:
        try:
            if video_recorder is not None:
                video_recorder.close()
        finally:
            env.close()


def main() -> int:
    args = _arguments()
    if not _deadline_ok(args.deadline_utc):
        raise RuntimeError("deadline UTC has already passed")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    task_path, task = _load_nominal_contract(args.source_root, args.height_mode)
    source_root = args.source_root.expanduser().resolve(strict=True)
    from isaaclab.app import AppLauncher
    launcher_args: dict[str, Any] = {"headless": True, "device": args.device}
    if args.record_video:
        width, height = VIDEO_RESOLUTIONS[args.video_resolution]
        launcher_args.update({"enable_cameras": True, "width": width, "height": height})
    app = AppLauncher(launcher_args).app
    exit_code = 1
    try:
        exit_code = _run(args, source_root, task_path, task)
        return exit_code
    except BaseException as error:
        traceback.print_exc()
        artifact_type = ARTIFACT_TYPE if args.cable_mode == "physical" else NO_CABLE_ARTIFACT_TYPE
        _write_json(args.output_dir / "failure.json", {"artifact_type": artifact_type,
                    "status": "invalid", "error_type": type(error).__name__, "error": str(error),
                    "nominal_controller_task_success": None, "full_height_varying_task_success": None,
                    "training_executed": False})
        raise
    finally:
        try:
            import omni.kit.app
            omni.kit.app.get_app().post_quit(exit_code)
        finally:
            app.close(skip_cleanup=bool(args.record_video and exit_code == 0))


if __name__ == "__main__":
    sys.exit(main())
