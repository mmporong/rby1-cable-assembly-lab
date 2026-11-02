from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rby1_cable_assembly import baseline


def test_condition_names_nominal_height_and_seeded_reset_perturbation():
    assert "nominal_height" in baseline.CONDITION
    assert "train_seed" in baseline.CONDITION
    assert "reset_perturbation" in baseline.CONDITION
    assert "pose_only" not in baseline.CONDITION


def test_link_reset_transforms_preserve_centers_and_native_xyzw_order():
    points = ((0.0, 0.0, 1.0), (0.0, 0.1, 1.0), (0.1, 0.1, 1.0))
    transforms = baseline.link_reset_transforms_xyzw(points)
    assert transforms.shape == (2, 7)
    np.testing.assert_allclose(transforms[:, :3], ((0.0, 0.05, 1.0), (0.05, 0.1, 1.0)))
    assert transforms[0, 3:] == pytest.approx((0.0, 0.0, 0.0, 1.0))
    assert transforms[1, 3:] == pytest.approx((0.0, 0.0, -(2**-0.5), 2**-0.5))


@pytest.mark.parametrize("points", [
    ((0.0, 0.0, 0.0),),
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (float("nan"), 0.0, 0.0)),
])
def test_link_reset_transforms_reject_invalid_boundaries(points):
    with pytest.raises(ValueError):
        baseline.link_reset_transforms_xyzw(points)


def test_independent_success_requires_terminal_valid_and_success():
    values = {"terminal_mask": [True],
              "independent_eval_valid": [True], "independent_eval_success": [True]}
    assert baseline.independent_success_from_snapshot(values)
    values["terminal_mask"] = [False]
    assert not baseline.independent_success_from_snapshot(values)
    values["terminal_mask"] = [True]
    values["independent_eval_valid"] = [False]
    assert not baseline.independent_success_from_snapshot(values)
    values["independent_eval_valid"] = [True]
    values["independent_eval_success"] = [False]
    assert not baseline.independent_success_from_snapshot(values)
    assert not baseline.independent_success_from_snapshot({})


def test_deadline_requires_timezone_and_normalizes():
    with pytest.raises(argparse.ArgumentTypeError, match="timezone"):
        baseline._deadline("2030-01-01T00:00:00")
    assert baseline._deadline("2030-01-01T09:00:00+09:00") == datetime(
        2030, 1, 1, tzinfo=UTC)
    now = datetime.now(UTC)
    assert baseline._deadline_ok(now + timedelta(seconds=10))
    assert not baseline._deadline_ok(now - timedelta(seconds=10))


def test_nominal_contract_rejects_height_variation_before_filesystem(tmp_path: Path):
    with pytest.raises(ValueError, match="height variation"):
        baseline._load_nominal_contract(tmp_path, "height_varying")


def test_json_writer_handles_numpy_and_rejects_nan(tmp_path: Path):
    target = tmp_path / "report.json"
    baseline._write_json(target, {"value": np.asarray([1.0]), "ok": np.bool_(True)})
    assert json.loads(target.read_text()) == {"value": 1.0, "ok": True}
    assert not target.with_suffix(".json.tmp").exists()
    with pytest.raises(ValueError):
        baseline._write_json(target, {"bad": float("nan")})


def test_json_writer_normalizes_nested_detached_cpu_tensors(tmp_path: Path):
    class FakeTensor:
        def __init__(self, value):
            self.value = np.asarray(value)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.value

    target = tmp_path / "tensor-report.json"
    baseline._write_json(target, {
        "terminal_evaluation": {
            "valid": FakeTensor([True]),
            "measurements": [FakeTensor([1.25, 2.5]), {"step": FakeTensor(7)}],
        },
    })
    assert json.loads(target.read_text()) == {
        "terminal_evaluation": {
            "valid": True,
            "measurements": [[1.25, 2.5], {"step": 7}],
        },
    }


def test_source_immutability_requires_assets_and_task_config_sha():
    assets = {"robot.usd": "abc", "plug.usd": "def"}
    baseline.verify_source_unchanged(assets, dict(assets), "task-a", "task-a")
    with pytest.raises(RuntimeError, match="assets changed"):
        baseline.verify_source_unchanged(
            assets, {"robot.usd": "changed"}, "task-a", "task-a"
        )
    with pytest.raises(RuntimeError, match="task config changed"):
        baseline.verify_source_unchanged(assets, dict(assets), "task-a", "task-b")


def test_link_reset_writes_both_states_with_required_indices():
    calls = []

    class RequiredIndicesView:
        def set_transforms(self, data, indices):
            calls.append(("transforms", data, indices))

        def set_velocities(self, data, indices):
            calls.append(("velocities", data, indices))

    transforms = object()
    velocities = object()
    indices = object()
    baseline.write_link_reset_state(RequiredIndicesView(), transforms, velocities, indices)
    assert calls == [
        ("transforms", transforms, indices),
        ("velocities", velocities, indices),
    ]


def test_controller_sample_preserves_raw_phase_contact_and_reason_evidence():
    snapshot = {
        "terminal_mask": np.asarray([False]),
        "timestamp_s": np.asarray([49.7]),
        "phase": np.asarray([3]),
        "phase_name_by_code": {0: "pregrasp", 3: "align"},
        "object_order": ("socket", "plug"),
        "object_poses_world_wxyz": np.zeros((1, 2, 7)),
        "ee_poses_world_wxyz": np.ones((1, 2, 7)),
        "revolute_joint_names": ("torso_0", "left_arm_0"),
        "revolute_joint_positions_rad": np.asarray([[0.1, 0.2]]),
        "grip_live": np.asarray([[True, False]]),
        "finger_contact_force_n": np.asarray([[1.1, 1.2, 0.0, 0.0]]),
        "finger_non_target_force_w": np.zeros((1, 4, 3)),
        "forbidden_robot_body_names": ("link_torso_0",),
        "forbidden_robot_forces_w": np.asarray([[[4.485, 0.0, 0.0]]]),
        "forbidden_palm_forces_w": np.zeros((1, 2, 3)),
        "forbidden_contact_load_n": np.asarray([4.485]),
        "forbidden_contact_load_source": "filtered_pairs_sum_abs_normal_forces",
        "termination_reason_code": np.asarray([6]),
        "termination_reason_by_code": {0: "none", 6: "forbidden_contact"},
    }
    result = baseline.controller_sample_from_snapshot(
        snapshot, 1490,
        {"forbidden_contact_force_n": 1.0, "hard_contact_force_n": 25.0},
    )
    assert result["phase_code"] == 3
    assert result["phase_name"] == "align"
    assert result["termination_reason"] == "forbidden_contact"
    assert result["thresholds_n"] == {
        "forbidden_contact_force_n": 1.0,
        "hard_contact_force_n": 25.0,
    }
    assert result["snapshot"]["forbidden_robot_body_names"] == ("link_torso_0",)
    assert result["snapshot"]["forbidden_palm_forces_w"].shape == (1, 2, 3)
    assert result["snapshot"]["finger_non_target_force_w"].shape == (1, 4, 3)
    json.dumps(baseline._json_value(result), allow_nan=False)



def test_controller_telemetry_keeps_raw_and_applied_drive_targets_distinct():
    raw = np.zeros((1, 20))
    raw[0, 1] = 0.9345
    applied = raw.copy()
    applied[0, 1] = 0.94
    gravity = np.zeros((1, 20))
    gravity[0, 1] = 31.5
    snapshot = {
        "phase": np.asarray([0]),
        "raw_joint_reference_rad": raw,
        "applied_joint_position_target_rad": applied,
        "model_gravity_torque_nm": gravity,
    }
    sample = baseline._json_value(
        baseline.controller_sample_from_snapshot(snapshot, 1, {})
    )["snapshot"]
    assert sample["raw_joint_reference_rad"][0][1] == pytest.approx(0.9345)
    assert sample["applied_joint_position_target_rad"][0][1] == pytest.approx(0.94)
    assert sample["model_gravity_torque_nm"][0][1] == pytest.approx(31.5)
    assert raw[0, 1] == pytest.approx(0.9345)


def test_jsonl_record_is_normalized_and_flushed():
    class FlushTrackingStream(io.StringIO):
        flush_count = 0

        def flush(self):
            self.flush_count += 1
            super().flush()

    stream = FlushTrackingStream()
    baseline._write_jsonl_record(stream, {"value": np.asarray([2.5])})
    assert stream.flush_count == 1
    assert json.loads(stream.getvalue()) == {"value": 2.5}


def test_video_and_no_cable_cli_contract(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(sys, "argv", [
        "baseline", "--source-root", str(tmp_path), "--output-dir", str(tmp_path / "out"),
        "--cable-mode", "none", "--record-video", "--render-every", "7",
        "--video-resolution", "640x360", "--video-fps", "24",
    ])
    args = baseline._arguments()
    assert args.cable_mode == "none"
    assert args.record_video
    assert args.render_every == 7
    assert baseline.VIDEO_RESOLUTIONS[args.video_resolution] == (640, 360)
    assert args.video_fps == 24


def test_timed_video_manifest_uses_simulator_time_not_capture_count(tmp_path: Path):
    frames = []
    for index, timestamp in enumerate((0.0, 0.5, 2.0)):
        frame = tmp_path / f"frame-{index}.png"
        frame.touch()
        frames.append({"path": str(frame), "timestamp_s": timestamp})
    manifest = tmp_path / "frames.ffconcat"
    duration = baseline.write_timed_ffconcat(manifest, frames, fps=10)
    text = manifest.read_text()
    assert duration == pytest.approx(2.1)
    assert "duration 0.500000000" in text
    assert "duration 1.500000000" in text
    assert "duration 0.100000000" in text
    assert text.count("file ") == 4


def test_video_phase_change_detection_uses_last_actual_frame():
    recorder = baseline.RuntimeVideoRecorder.__new__(baseline.RuntimeVideoRecorder)
    recorder.frame_records = [{"phase_code": 0}]
    assert not recorder.phase_changed({"phase": np.asarray([0])})
    assert recorder.phase_changed({"phase": np.asarray([1])})


def test_ffmpeg_resolution_falls_back_to_imageio_bundled(monkeypatch, tmp_path: Path):
    executable = tmp_path / "bundled-ffmpeg"
    executable.touch()
    monkeypatch.setattr(baseline.shutil, "which", lambda _: None)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", SimpleNamespace(
        get_ffmpeg_exe=lambda: str(executable),
    ))
    assert baseline.resolve_ffmpeg_executable() == (
        str(executable), "imageio_ffmpeg_bundled_executable",
    )


def test_video_validation_falls_back_to_imageio_metadata_and_decodes(monkeypatch, tmp_path: Path):
    calls = []

    def read_frames(path, **kwargs):
        calls.append((path, kwargs))
        yield {"source_size": (2, 1), "duration": 2.1, "fps": 10.0, "codec": "h264"}
        yield b"\x00" * 6

    monkeypatch.setattr(baseline.shutil, "which", lambda _: None)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", SimpleNamespace(read_frames=read_frames))
    result = baseline.validate_runtime_video(tmp_path / "video.mp4", (2, 1), 2.1, 10)
    assert result["validation_tool"] == "imageio_ffmpeg.read_frames"
    assert result["decoded_first_frame"]
    assert result["decoded_near_end_frame"]
    assert calls[0][1]["input_params"] == []
    assert calls[1][1]["input_params"][0] == "-ss"
