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
from contextlib import ExitStack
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
}
VIDEO_RESOLUTIONS = {"640x360": (640, 360), "960x540": (960, 540)}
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
    parser.add_argument("--render-every", type=int, default=10)
    parser.add_argument("--video-resolution", choices=tuple(VIDEO_RESOLUTIONS), default="960x540")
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


class RuntimeVideoRecorder:
    """Render-only RGB capture; no writer hooks or physics stepping."""

    def __init__(self, env: Any, output_dir: Path, resolution: tuple[int, int], fps: int,
                 deadline_utc: datetime | None = None):
        import omni.replicator.core as rep
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import Gf, UsdGeom

        self.env, self.output_dir, self.resolution, self.fps = env, output_dir, resolution, fps
        self.deadline_utc = deadline_utc
        self.frames_dir = output_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=False)
        self.timeline_path = output_dir / "timeline.jsonl"
        self.timeline = self.timeline_path.open("x", encoding="utf-8")
        self.video_path = output_dir / "rollout.mp4"
        self.frame_records: list[dict[str, Any]] = []
        self._closed = False
        rep.orchestrator.set_capture_on_play(False)
        stage = get_current_stage()
        camera_path = "/World/BaselineRuntimeCamera"
        camera = UsdGeom.Camera.Define(stage, camera_path)
        camera.CreateFocalLengthAttr(30.0)
        camera.CreateHorizontalApertureAttr(36.0)
        eye, lookat = Gf.Vec3d(*VIDEO_CAMERA["eye_world_m"]), Gf.Vec3d(*VIDEO_CAMERA["lookat_world_m"])
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, lookat, Gf.Vec3d(0, 0, 1)).GetInverse())
        self.render_product = rep.create.render_product(camera_path, resolution)
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.annotator.attach([self.render_product])

    def capture(self, control_step: int, snapshot: dict[str, Any] | None) -> None:
        from PIL import Image

        warmup = 16 if not self.frame_records else 1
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
        record = {"frame_index": index, "control_step": control_step, "timestamp_s": timestamp,
                  "phase_code": phase_code, "phase_name": phase_name, "path": str(path),
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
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
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                   "-i", str(concat_path), "-vf", f"fps={self.fps}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(self.video_path)]
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True,
            timeout=_subprocess_timeout(self.deadline_utc, 180),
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
        return {"validated": True, "path": str(self.video_path),
                "sha256": hashlib.sha256(self.video_path.read_bytes()).hexdigest(),
                "frame_count": len(self.frame_records),
                "resolution": list(self.resolution), "fps": self.fps, "camera": VIDEO_CAMERA,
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
            anchor = matrix.Transform(Gf.Vec3d(*PLUG_LOCAL_CABLE_ANCHOR_M))
            direction = matrix.TransformDir(Gf.Vec3d(0.0, -1.0, 0.0)).GetNormalized()
            config = PhysicalCableConfig(
                prim_path=f"{env_root}/PhysicalCable", plug_prim_path=plug_path,
                table_top_z_m=float(task["table"]["top_height_m"]),
            )
            layout_factory = getattr(self, "height_cable_initial_boundaries", None)
            boundaries = None if layout_factory is None else layout_factory(tuple(anchor), tuple(direction), config)
            self._physical_cable = author_physical_cable(
                stage, plug_path, tuple(anchor), tuple(direction), config,
                plug_local_anchor=PLUG_LOCAL_CABLE_ANCHOR_M,
                boundaries=boundaries,
            )
            for link in self._physical_cable.link_paths:
                UsdGeom.Gprim(stage.GetPrimAtPath(link + "/Collider")).CreateDisplayColorAttr().Set(
                    [Gf.Vec3f(0.95, 0.32, 0.06)]
                )
            self._cable_authored_plug_position = np.asarray(matrix.ExtractTranslation(), dtype=np.float32)
            self._cable_authored_before_first_reset = True

        def __init__(self, cfg, render_mode=None, **kwargs):
            super().__init__(cfg, render_mode, **kwargs)
            view = self.sim.physics_sim_view
            if view is None or not view.is_valid:
                raise RuntimeError("first reset did not provide a valid physics tensor view")
            self._physical_cable.bind_simulation(simulation_view=view)
            self._cable_link_view = view.create_rigid_body_view(self._physical_cable.link_paths)
            assert_view_paths(self._cable_link_view, self._physical_cable.link_paths)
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
                measurement = self._physical_cable.measure()
                self._terminal_cable_measurement = measurement
                snapshot = self.extras.get("terminal_snapshot")
                if isinstance(snapshot, dict):
                    snapshot["physical_cable"] = measurement
            return terminated, truncated

        def physical_cable_measurement(self) -> dict[str, Any]:
            return self._physical_cable.measure()

        def physical_cable_report(self) -> dict[str, Any]:
            return {**self._physical_cable.describe(), "condition": CONDITION,
                    "authored_before_first_reset": self._cable_authored_before_first_reset,
                    "episode_reset_supported": True, "reset_count": self._cable_reset_count,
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
            )
            video_recorder.capture(0, None)
        with ExitStack() as stack:
            controller_samples = stack.enter_context(
                (args.output_dir / "controller-samples.jsonl").open("x", encoding="utf-8")
            )
            cable_samples = (stack.enter_context(
                (args.output_dir / "cable-samples.jsonl").open("x", encoding="utf-8")
            ) if args.cable_mode == "physical" else None)
            for step in range(1, maximum + 1):
                if not _deadline_ok(args.deadline_utc):
                    raise RuntimeError("deadline UTC passed during nominal rollout")
                actions = torch.zeros((1, int(cfg.action_space)), device=env.device)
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
            video_report = video_recorder.finalize()
            video_report.update({
                "render_every_control_steps": args.render_every,
                "control_dt_s": dt,
                "phase_change_frames": True,
                "first_frame_after_reset_before_control": True,
                "terminal_frame_captured": False if terminal_observed else None,
                "terminal_frame_note": (None if not terminal_observed else
                    "terminal state remains in terminal_snapshot telemetry; DirectRLEnv resets before step returns"),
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
