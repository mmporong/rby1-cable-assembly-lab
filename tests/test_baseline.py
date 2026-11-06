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
    assert not args.video_presentation
    assert args.render_every == 7
    assert baseline.VIDEO_RESOLUTIONS[args.video_resolution] == (640, 360)
    assert args.video_fps == 24


def test_presentation_video_is_opt_in_and_defaults_to_actual_1080p(
    monkeypatch, tmp_path: Path
):
    monkeypatch.setattr(sys, "argv", [
        "baseline", "--source-root", str(tmp_path),
        "--output-dir", str(tmp_path / "out"),
        "--record-video", "--video-presentation",
    ])
    args = baseline._arguments()
    assert args.record_video
    assert args.video_presentation
    assert args.video_resolution == "1920x1080"
    assert baseline.VIDEO_RESOLUTIONS[args.video_resolution] == (1920, 1080)


def test_presentation_video_rejects_missing_video_recorder(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(sys, "argv", [
        "baseline", "--source-root", str(tmp_path),
        "--output-dir", str(tmp_path / "out"), "--video-presentation",
    ])
    with pytest.raises(SystemExit):
        baseline._arguments()


def test_diagnostic_video_keeps_legacy_default_resolution(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(sys, "argv", [
        "baseline", "--source-root", str(tmp_path),
        "--output-dir", str(tmp_path / "out"), "--record-video",
    ])
    args = baseline._arguments()
    assert not args.video_presentation
    assert args.video_resolution == "960x540"


def _presentation_snapshot(
    *, phase_name="align", distance_m=0.18, midpoint=(0.4, 0.0, 0.9), grip=True
):
    half = distance_m * 0.5
    socket = [midpoint[0], midpoint[1] + half, midpoint[2], 1.0, 0.0, 0.0, 0.0]
    plug = [midpoint[0], midpoint[1] - half, midpoint[2], 1.0, 0.0, 0.0, 0.0]
    phase_codes = {"align": 3, "insert": 4, "retract": 5, "abort": 7}
    return {
        "phase": np.asarray([phase_codes[phase_name]]),
        "phase_name_by_code": {value: key for key, value in phase_codes.items()},
        "object_order": ["socket", "plug"],
        "object_poses_world_wxyz": np.asarray([[socket, plug]]),
        "grip_proven": np.asarray([[grip, grip]]),
    }


def test_presentation_camera_uses_three_capture_gate_and_return_hysteresis():
    selector = baseline.PresentationCameraSelector()
    goal = (0.4, 0.0, 0.9)
    first = selector.observe(_presentation_snapshot(), goal)
    second = selector.observe(_presentation_snapshot(), goal)
    third = selector.observe(_presentation_snapshot(), goal)
    assert [first["camera_name"], second["camera_name"], third["camera_name"]] == [
        "wide", "wide", "close",
    ]
    assert third["eligible_capture_streak"] == 3
    assert third["camera_changed"]
    assert third["measurement"]["grip_proven_both"]
    assert third["measurement"]["object_root_distance_m"] == pytest.approx(0.18)

    held = selector.observe(_presentation_snapshot(distance_m=0.25), goal)
    assert held["camera_name"] == "close"
    returned = selector.observe(_presentation_snapshot(distance_m=0.28), goal)
    assert returned["camera_name"] == "wide"
    assert returned["camera_changed"]


def test_presentation_camera_returns_on_abort_and_rejects_wrong_object_order():
    selector = baseline.PresentationCameraSelector()
    goal = (0.4, 0.0, 0.9)
    for _ in range(3):
        selector.observe(_presentation_snapshot(), goal)
    aborted = selector.observe(_presentation_snapshot(phase_name="abort"), goal)
    assert aborted["camera_name"] == "wide"
    bad = _presentation_snapshot()
    bad["object_order"] = ["plug", "socket"]
    with pytest.raises(RuntimeError, match="object_order"):
        selector.observe(bad, goal)


def test_presentation_close_camera_tracks_assembly_height_without_changing_wide():
    wide = baseline.presentation_camera_pose("wide", (0.4, 0.0, 1.1))
    close = baseline.presentation_camera_pose("close", (0.4, 0.0, 1.1))
    assert wide == baseline.PRESENTATION_CAMERAS["wide"]
    assert wide["focal_length_mm"] == pytest.approx(30.0)
    assert close["eye_world_m"] == pytest.approx((1.65, -0.02, 1.18))
    assert close["lookat_world_m"] == pytest.approx((0.40, -0.022, 1.10))
    assert close["focal_length_mm"] == pytest.approx(32.0)


def test_tabletop_camera_keeps_floor_visible_and_close_tracks_new_assembly_xy():
    wide = baseline.presentation_camera_pose("wide", (.55, .02, 1.02), tabletop_floor=True)
    assert wide["lookat_world_m"][2] < .68
    assert wide["eye_world_m"][1] < -.4095
    close = baseline.presentation_camera_pose("close", (.55, .02, 1.02))
    assert close["lookat_world_m"] == pytest.approx((.55, -.002, 1.02))


def test_tabletop_close_orbit_stays_near_above_the_bench_and_circles_the_seam():
    goal = (.55, 0.0, .90)
    seam = np.asarray((.55, -.015, .90))
    bench_top_z = .68
    eyes, focal_lengths = [], []
    for step in (0, 450, 900, 5000):
        close = baseline.presentation_camera_pose("close", goal, tabletop_floor=True, shot_step=step)
        eye = np.asarray(close["eye_world_m"])
        assert close["lookat_world_m"] == pytest.approx(tuple(seam))
        assert np.linalg.norm(eye - seam) == pytest.approx(.40)
        assert eye[2] > bench_top_z and eye[0] > seam[0]
        eyes.append(eye)
        focal_lengths.append(close["focal_length_mm"])
    assert eyes[0][1] < seam[1] < eyes[2][1]
    assert eyes[0][2] < seam[2] < eyes[2][2]
    assert eyes[3] == pytest.approx(eyes[2])
    assert focal_lengths[0] < focal_lengths[1] < focal_lengths[2] == focal_lengths[3]


def test_orbit_pose_depends_on_the_step_not_on_how_often_frames_are_rendered():
    target = (.55, -.25, .69)
    first = baseline.tabletop_orbit_pose("grasp_plug", target, 85)
    assert baseline.tabletop_orbit_pose("grasp_plug", target, 85) == first
    assert first["eye_world_m"] != baseline.tabletop_orbit_pose("grasp_plug", target, 86)["eye_world_m"]


def _grasp_snapshot(phase_name, *, wrist_gap_m=.4, socket_z=.69):
    codes = {"pregrasp": 0, "close": 1, "check_lift": 2, "align": 3, "abort": 7}
    return {
        "object_order": ["socket", "plug"],
        "object_poses_world_wxyz": [[.55, .24, socket_z, 1, 0, 0, 0], [.55, -.25, .69, 1, 0, 0, 0]],
        "ee_poses_world_wxyz": [[.55, .24, 1.0, 1, 0, 0, 0], [.55, -.25, .69 + wrist_gap_m, 1, 0, 0, 0]],
        "grip_proven": [False, False],
        "phase": codes[phase_name],
        "phase_name_by_code": {str(code): name for name, code in codes.items()},
    }


def test_grasp_shots_follow_the_right_grasp_then_the_left_lift_and_return_once():
    selector = baseline.PresentationCameraSelector(grasp_shots=True)
    goal = (.55, 0.0, .90)
    assert selector.observe(_grasp_snapshot("pregrasp"), goal)["camera_name"] == "wide"
    entered = selector.observe(_grasp_snapshot("pregrasp", wrist_gap_m=.30), goal)
    assert entered["camera_name"] == "grasp_plug"
    assert entered["shot_target_world_m"] == pytest.approx([.55, -.25, .69])
    assert selector.observe(_grasp_snapshot("close", wrist_gap_m=.25), goal)["camera_name"] == "grasp_plug"
    lifted = selector.observe(_grasp_snapshot("check_lift", wrist_gap_m=.25), goal)
    assert lifted["camera_name"] == "grasp_socket"
    assert lifted["shot_target_world_m"] == pytest.approx([.55, .24, .69])
    rising = selector.observe(_grasp_snapshot("align", wrist_gap_m=.25, socket_z=.74), goal)
    assert rising["camera_name"] == "grasp_socket"
    left = selector.observe(_grasp_snapshot("align", wrist_gap_m=.25, socket_z=.76), goal)
    assert left["camera_name"] == "wide"
    assert selector.observe(_grasp_snapshot("pregrasp", wrist_gap_m=.25), goal)["camera_name"] == "wide"
    assert selector.cut_count == 3


def test_grasp_shot_returns_to_wide_on_abort_and_plain_selector_ignores_grasps():
    goal = (.55, 0.0, .90)
    selector = baseline.PresentationCameraSelector(grasp_shots=True)
    selector.observe(_grasp_snapshot("pregrasp", wrist_gap_m=.30), goal)
    assert selector.observe(_grasp_snapshot("abort", wrist_gap_m=.30), goal)["camera_name"] == "wide"
    plain = baseline.PresentationCameraSelector()
    assert plain.observe(_grasp_snapshot("pregrasp", wrist_gap_m=.30), goal)["camera_name"] == "wide"


def test_runtime_camera_near_plane_does_not_cut_the_closest_view():
    from pxr import Usd

    stage = Usd.Stage.CreateInMemory()
    camera = baseline.define_runtime_camera(stage, "/World/Camera")
    near, far = camera.GetClippingRangeAttr().Get()
    assert near < .1
    assert far > 10.
    assert camera.GetHorizontalApertureAttr().Get() == pytest.approx(36.)


def test_runtime_cable_configuration_uses_task_dimensions_and_anchor():
    task = {"table": {"top_height_m": .75}, "height_runtime_overlay": {
        "cable_model": {"link_count": 96, "total_length_m": 2., "radius_m": .004,
                        "total_mass_kg": .06},
        "plug_local_cable_anchor_m": [0, -.01637, .000915]}}
    config, anchor = baseline.runtime_cable_configuration(task, "/World/envs/env_0")
    assert config.link_count == 96
    assert config.total_length_m == 2.
    assert config.radius_m == .004
    assert config.prim_path == "/World/envs/env_0/PhysicalCable"
    assert anchor == (0, -.01637, .000915)


def test_floor_contact_evidence_uses_filtered_force_and_physics_dt():
    class ContactView:
        def get_contact_force_matrix(self, dt):
            assert dt == 1 / 240
            return np.asarray([[[0., 0., .1]], [[0., 0., 0.]], [[0., 0., .2]]])
    result = baseline.floor_contact_measurement(ContactView(), 1 / 240)
    assert result["floor_contact_link_count"] == 2
    assert result["floor_contact_total_normal_force_n"] == pytest.approx(.3)
    assert result["floor_contact_source"] == "physx_ground_filtered_normal_forces"


def test_runtime_camera_applies_each_view_focal_length():
    from pxr import Gf

    class RecordedAttribute:
        def __init__(self):
            self.values = []

        def Set(self, value):
            self.values.append(value)

    recorder = baseline.RuntimeVideoRecorder.__new__(baseline.RuntimeVideoRecorder)
    recorder.presentation = True
    recorder.assembly_goal_world_m = (0.4, 0.0, 0.9)
    recorder._Gf = Gf
    recorder._camera_transform = RecordedAttribute()
    recorder._camera_focal_length = RecordedAttribute()

    recorder._set_camera("wide")
    recorder._set_camera("close")

    assert recorder._camera_focal_length.values == pytest.approx([30.0, 32.0])
    assert recorder.camera_name == "close"
    assert len(recorder._camera_transform.values) == 2

    recorder.presentation = False
    recorder._set_camera("diagnostic")
    assert recorder._camera_focal_length.values[-1] == pytest.approx(30.0)


def test_presentation_timeline_records_actual_close_focal_length(
    tmp_path: Path, monkeypatch
):
    class FakeImage:
        @staticmethod
        def fromarray(_array):
            return SimpleNamespace(save=lambda path: path.write_bytes(b"fake-png"))

    monkeypatch.setitem(sys.modules, "PIL", SimpleNamespace(Image=FakeImage))
    recorder = baseline.RuntimeVideoRecorder.__new__(baseline.RuntimeVideoRecorder)
    recorder.presentation = True
    recorder.assembly_goal_world_m = (0.4, 0.0, 0.9)
    recorder.camera_selector = None
    recorder.camera_name = "close"
    recorder.frames_dir = tmp_path / "frames"
    recorder.frames_dir.mkdir()
    recorder.timeline_path = tmp_path / "timeline.jsonl"
    recorder.timeline = recorder.timeline_path.open("x", encoding="utf-8")
    recorder.frame_records = []
    recorder.resolution = (2, 2)
    recorder.env = SimpleNamespace(sim=SimpleNamespace(render=lambda: None))
    recorder.annotator = SimpleNamespace(
        get_data=lambda: np.asarray(
            [[[0, 0, 0], [255, 0, 0]], [[0, 255, 0], [0, 0, 255]]],
            dtype=np.uint8,
        )
    )
    snapshot = {
        "phase": np.asarray([3]),
        "phase_name_by_code": {3: "align"},
        "timestamp_s": np.asarray([1.25]),
    }

    recorder.capture(11, snapshot)
    recorder.timeline.close()

    record = json.loads(recorder.timeline_path.read_text())
    assert record["camera_name"] == "close"
    assert record["focal_length_mm"] == pytest.approx(32.0)
    assert record["camera_eye_world_m"] == pytest.approx([1.65, -0.02, 0.98])
    assert recorder.frame_records[0] == record


def test_ground_visual_edit_guard_rejects_any_protected_change():
    fingerprint = {
        "collision_prims": [{"path": "/World/Ground/Plane", "collision_enabled": True}],
        "purpose_attributes": [{"path": "/World/Ground/Plane", "purpose": "default"}],
        "physics_material_bindings": [],
    }
    baseline.assert_ground_protected_unchanged(fingerprint, dict(fingerprint))
    changed = {**fingerprint, "collision_prims": [
        {"path": "/World/Ground/Plane", "collision_enabled": False}
    ]}
    with pytest.raises(RuntimeError, match="changed collider"):
        baseline.assert_ground_protected_unchanged(fingerprint, changed)


def test_presentation_ground_authors_universal_material_without_physics_changes():
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateInMemory()
    ground = UsdGeom.Xform.Define(stage, "/World/Ground")
    plane = UsdGeom.Mesh.Define(stage, "/World/Ground/Plane")
    plane.CreatePurposeAttr("render")
    collision = UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
    collision.CreateCollisionEnabledAttr(True)
    physics_material = UsdShade.Material.Define(stage, "/World/PhysicsGround")
    UsdShade.MaterialBindingAPI.Apply(plane.GetPrim()).Bind(
        physics_material, materialPurpose="physics"
    )
    before = baseline._ground_protected_fingerprint(stage, str(ground.GetPath()))

    report = baseline.apply_presentation_ground_material(stage)

    after = baseline._ground_protected_fingerprint(stage, str(ground.GetPath()))
    assert before == after
    assert report["protected_fingerprint_equal"]
    assert report["collision_or_physics_material_changed"] is False
    assert collision.GetCollisionEnabledAttr().Get() is True
    assert plane.GetPurposeAttr().Get() == "render"
    assert plane.GetPrim().GetRelationship("material:binding:physics").GetTargets() == [
        physics_material.GetPath()
    ]
    assert plane.GetPrim().GetRelationship("material:binding").GetTargets() == [
        stage.GetPrimAtPath(baseline.PRESENTATION_GROUND["material_path"]).GetPath()
    ]
    material = UsdShade.Material(
        stage.GetPrimAtPath(baseline.PRESENTATION_GROUND["material_path"])
    )
    surface_source = material.ComputeSurfaceSource()
    assert surface_source[0]
    assert surface_source[0].GetPrim().GetPath() == material.GetPath().AppendChild("Surface")
    bound_visual_material = UsdShade.MaterialBindingAPI(plane).ComputeBoundMaterial()
    assert bound_visual_material[0].GetPath() == material.GetPath()
    bound_physics_material = UsdShade.MaterialBindingAPI(plane).ComputeBoundMaterial(
        materialPurpose="physics"
    )
    assert bound_physics_material[0].GetPath() == physics_material.GetPath()


class _TerminalHookEnv:
    num_envs = 1

    def __init__(self, events):
        self.events = events
        self.extras = {
            "terminal_snapshot": {
                "terminal_mask": np.asarray([True]),
                "phase": np.asarray([7]),
            }
        }

    def _get_dones(self):
        self.events.append("dones")
        return np.asarray([True]), np.asarray([False])

    def step(self):
        result = self._get_dones()
        self.events.append("reward")
        self.events.append("reset")
        return result


class _TerminalHookRecorder:
    def __init__(self, events, *, fail=False):
        self.events = events
        self.fail = fail
        self.calls = []

    def capture(self, control_step, snapshot):
        self.events.append("capture")
        self.calls.append((control_step, snapshot))
        if self.fail:
            raise RuntimeError("capture failed")


def test_terminal_frame_hook_captures_before_reward_reset_and_without_duplicates():
    events = []
    env = _TerminalHookEnv(events)
    recorder = _TerminalHookRecorder(events)
    assert "_get_dones" not in env.__dict__
    with baseline.terminal_frame_capture(env, recorder) as hook:
        hook.control_step = 17
        result = env.step()
        env._get_dones()
    assert np.array_equal(result[0], np.asarray([True]))
    assert events[:4] == ["dones", "capture", "reward", "reset"]
    assert len(recorder.calls) == 1
    assert hook.captured_control_steps == [17]
    assert "_get_dones" not in env.__dict__


def test_terminal_frame_hook_restores_existing_shadow_after_capture_exception():
    events = []
    env = _TerminalHookEnv(events)
    previous = env._get_dones
    env._get_dones = previous
    recorder = _TerminalHookRecorder(events, fail=True)
    with (
        pytest.raises(RuntimeError, match="capture failed"),
        baseline.terminal_frame_capture(env, recorder) as hook,
    ):
        hook.control_step = 4
        env.step()
    assert env.__dict__["_get_dones"] is previous


def test_terminal_frame_hook_fails_closed_without_terminal_snapshot_and_restores():
    events = []
    env = _TerminalHookEnv(events)
    env.extras = {}
    recorder = _TerminalHookRecorder(events)
    with (
        pytest.raises(RuntimeError, match="terminal_snapshot"),
        baseline.terminal_frame_capture(env, recorder) as hook,
    ):
        hook.control_step = 5
        env.step()
    assert "_get_dones" not in env.__dict__
    assert recorder.calls == []


def test_terminal_frame_hook_rejects_multiple_environments():
    env = _TerminalHookEnv([])
    env.num_envs = 2
    with (
        pytest.raises(ValueError, match="exactly one"),
        baseline.terminal_frame_capture(env, _TerminalHookRecorder([])),
    ):
        pass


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
