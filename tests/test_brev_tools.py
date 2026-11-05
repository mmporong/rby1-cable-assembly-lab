from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "brev"


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"brev_tool_{name}", TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


packet = load("packet")
guard = load("guard")
runner = load("runner")
remote = load("remote")
stopper = load("stop_exact_instance")


def build_packet(tmp_path: Path, *extra: str) -> tuple[Path, dict]:
    args = packet.parser().parse_args(
        ["--run-id", "run-a", "--deadline-utc", "2030-01-01T00:00:00+00:00",
         "--evidence-root", str(tmp_path), "--allow-dirty", *extra]
    )
    return tmp_path / "run-a", packet.build(args)


def test_packet_pins_every_file_and_archive_matches(tmp_path):
    run_dir, meta = build_packet(tmp_path)
    spec = json.loads((run_dir / "packet/launch.json").read_text(encoding="utf-8"))
    assert {"runner.py", "bootstrap.py", "configs/task.json",
            "src/rby1_cable_assembly/height_controller.py"} <= set(spec["packet_sha256"])
    for name, expected in spec["packet_sha256"].items():
        assert hashlib.sha256((run_dir / "packet" / name).read_bytes()).hexdigest() == expected
    with tarfile.open(run_dir / "upload.tar.gz") as stream:
        members = stream.getmembers()
        assert len(members) == meta["file_count"]
        assert all(m.isfile() and not m.name.startswith("/") and ".." not in m.name for m in members)
        launch = stream.extractfile("launch.json").read()
    assert hashlib.sha256(launch).hexdigest() == meta["launch_sha256"]


def test_task_override_changes_only_the_packet_copy(tmp_path):
    run_dir, _ = build_packet(tmp_path, "--task-override", '{"cable_model": {"linear_damping": 0.5}}')
    task = json.loads((run_dir / "packet/configs/task.json").read_text(encoding="utf-8"))
    original = json.loads((TOOLS.parents[1] / "configs/task.json").read_text(encoding="utf-8"))
    assert task["cable_model"]["linear_damping"] == 0.5
    assert task["cable_model"]["link_count"] == original["cable_model"]["link_count"]
    assert "linear_damping" not in original["cable_model"]
    spec = json.loads((run_dir / "packet/launch.json").read_text(encoding="utf-8"))
    assert spec["task_override"] == {"cable_model": {"linear_damping": 0.5}}
    assert hashlib.sha256((run_dir / "packet/configs/task.json").read_bytes()).hexdigest() == spec["packet_sha256"]["configs/task.json"]


def test_stored_dt_override_applies_to_a_packet(tmp_path):
    run_dir, _ = build_packet(tmp_path, "--task-override", "@configs/dt_tabletop_override.json")
    task = json.loads((run_dir / "packet/configs/task.json").read_text(encoding="utf-8"))
    assert task["connector"]["name"] == "dt-sealed-v1"
    assert task["cable_model"]["static_friction"] == 2.0
    assert len(task["height_ik"]["preferred_joint_overrides_rad"]) == 20


def test_device_is_written_only_when_requested(tmp_path):
    run_dir, _ = build_packet(tmp_path, "--device", "cpu")
    assert json.loads((run_dir / "packet/launch.json").read_text(encoding="utf-8"))["device"] == "cpu"
    other, _ = build_packet(tmp_path / "default")
    assert "device" not in json.loads((other / "packet/launch.json").read_text(encoding="utf-8"))


def test_case_postures_select_the_requested_case(tmp_path):
    case_id = "height-d21d92c7e9b84f96"
    designed = json.loads((packet.REPO / "configs/dt_case_postures.json").read_text(encoding="utf-8"))[case_id]
    run_dir, _ = build_packet(tmp_path, "--task-override", "@configs/dt_tabletop_override.json",
                              "--case-id", case_id, "--case-postures", "configs/dt_case_postures.json")
    tuning = json.loads((run_dir / "packet/configs/task.json").read_text(encoding="utf-8"))["height_ik"]
    assert tuning["preferred_joint_overrides_rad"] == designed["preferred_joint_overrides_rad"]
    assert tuning["align_preferred_joint_overrides_rad"] == designed["align_preferred_joint_overrides_rad"]
    assert tuning["nullspace_gain"] == 0.3


def test_case_postures_refuse_an_unknown_case(tmp_path):
    with pytest.raises(SystemExit, match="no designed posture"):
        build_packet(tmp_path, "--case-id", "height-unknown", "--case-postures", "configs/dt_case_postures.json")


def test_deadline_in_z_form_is_written_for_python_310():
    assert packet.normalized_deadline("2030-01-01T00:00:00Z") == "2030-01-01T00:00:00+00:00"
    assert packet.normalized_deadline("2030-01-01T00:00:00+00:00") == "2030-01-01T00:00:00+00:00"


def test_packet_refuses_to_reuse_a_run_directory(tmp_path):
    build_packet(tmp_path)
    with pytest.raises(SystemExit):
        build_packet(tmp_path)


def test_runner_rejects_a_changed_packet_file(tmp_path, monkeypatch):
    run_dir, _ = build_packet(tmp_path)
    root = run_dir / "packet"
    spec = json.loads((root / "launch.json").read_text(encoding="utf-8"))
    (root / "configs/task.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(runner, "ROOT", root)
    with pytest.raises(AssertionError, match="configs/task.json"):
        runner.verify_packet(spec)


def test_runtime_budget_leaves_an_exit_margin_and_rejects_short_windows():
    now = datetime(2030, 1, 1, tzinfo=timezone.utc)
    spec = {"max_runtime_s": 1800, "deadline_utc": (now + timedelta(seconds=600)).isoformat()}
    assert runner.runtime_budget(spec, now) == 600 - runner.EXIT_MARGIN_S
    spec["deadline_utc"] = (now + timedelta(seconds=100)).isoformat()
    with pytest.raises(AssertionError):
        runner.runtime_budget(spec, now)


def sleeper():
    return [sys.executable, "-c", "import time; time.sleep(60)"]


def test_supervise_ends_a_child_that_hangs_after_writing_results(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    report = tmp_path / "report.json"
    report.write_text("{}", encoding="utf-8")
    with (tmp_path / "log").open("w") as log:
        code, ended = runner.supervise(sleeper(), None, 30, [report], log, poll_s=0.05, close_grace_s=0.1)
    assert (code, ended) == (0, True)


def test_supervise_does_not_end_a_child_while_results_are_still_changing(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    report = tmp_path / "report.json"
    report.write_text("{}", encoding="utf-8")
    with (tmp_path / "log").open("w") as log:
        code, ended = runner.supervise(sleeper(), None, 0.3, [report], log, poll_s=0.05, close_grace_s=30)
    assert (code, ended) == (runner.TIMEOUT_EXIT_CODE, False)


def test_supervise_reports_failure_when_only_the_failure_marker_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    failure = tmp_path / "failure.json"
    failure.write_text("{}", encoding="utf-8")
    with (tmp_path / "log").open("w") as log:
        code, ended = runner.supervise(sleeper(), None, 30, [failure], log, poll_s=0.05, close_grace_s=0.1)
    assert (code, ended) == (1, True)


def test_supervise_returns_the_child_exit_code(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    with (tmp_path / "log").open("w") as log:
        result = runner.supervise([sys.executable, "-c", "raise SystemExit(7)"], None, 30, [], log, poll_s=0.05)
    assert result == (7, False)


def test_height_command_omits_video_flags_when_recording_is_off(tmp_path):
    run_dir, _ = build_packet(tmp_path, "--no-video")
    spec = json.loads((run_dir / "packet/launch.json").read_text(encoding="utf-8"))
    command = runner.height_command(spec)
    assert "--record-video" not in command and "--video-presentation" not in command
    assert command[command.index("--case-id") + 1] == "height-bb6bd295ea715557"


def test_physics_summary_keeps_no_contact_visible():
    rows = [
        {"control_step": 5, "floor_contact_link_count": 0, "floor_contact_total_normal_force_n": 0.0,
         "lowest_point_z_m": 0.01, "max_joint_anchor_gap_m": 1e-4},
        {"control_step": 10, "floor_contact_link_count": 7, "floor_contact_total_normal_force_n": 0.2,
         "lowest_point_z_m": 0.0, "max_joint_anchor_gap_m": 3e-4},
    ]
    summary = runner.physics_summary(rows)
    assert summary["floor_contact_sample_count"] == 1
    assert summary["last_floor_contact_step"] == 10
    assert summary["floor_force_peak_n"] == 0.2
    assert runner.physics_summary([])["floor_contact_sample_count"] == 0


def test_guard_targets_one_instance_and_deadline_precedes_stop():
    command = guard.systemd_run_command("unit-a", 900, "org", "abc", "name", "/x/bin")
    assert command[:3] == ["systemd-run", "--user", "--unit=unit-a"]
    assert command[-6:] == ["--org", "org", "--instance-id", "abc", "--instance-name", "name"]
    assert "--property=Environment=PATH=/x/bin:/usr/local/bin:/usr/bin:/bin" in command
    armed = datetime(2030, 1, 1, tzinfo=timezone.utc)
    limits = guard.deadlines(armed, 900)
    job = datetime.fromisoformat(limits["job_deadline_utc"])
    stop = datetime.fromisoformat(limits["stop_deadline_utc"])
    assert stop - job == timedelta(seconds=guard.STOP_GRACE_S)
    with pytest.raises(ValueError):
        guard.deadlines(armed, guard.STOP_GRACE_S)


def fake_brev(monkeypatch, states: list[str], name: str = "name", failing: bool = False):
    """Serve scripted `ls` states so the stop logic runs without real Brev calls."""

    calls: list[list[str]] = []
    queue = list(states)

    def run(command, **_):
        calls.append(command)
        if command[3:5] == ["ls", "--json"]:
            state = queue.pop(0) if len(queue) > 1 else queue[0]
            body = {"workspaces": [{"id": "abc", "name": name, "status": state}]}
            return subprocess.CompletedProcess(command, 0, json.dumps(body), "")
        return subprocess.CompletedProcess(command, 1 if failing else 0, "", "")

    monkeypatch.setattr(stopper.subprocess, "run", run)
    monkeypatch.setattr(stopper.time, "sleep", lambda _: None)
    return calls


def test_stop_helper_confirms_stopped_state(monkeypatch):
    calls = fake_brev(monkeypatch, ["RUNNING", "STOPPING", "STOPPED"])
    report, code = stopper.stop_exact_instance("org", "abc", "name")
    assert code == 0 and report["status"] == "stopped"
    assert ["brev", "--org", "org", "stop", "--", "name"] in calls


def test_stop_helper_refuses_a_mismatched_name(monkeypatch):
    calls = fake_brev(monkeypatch, ["RUNNING"], name="other")
    report, code = stopper.stop_exact_instance("org", "abc", "name")
    assert code == 2 and report["status"] == "identity_mismatch"
    assert not any("stop" in command for command in calls)


def test_stop_helper_reports_an_unconfirmed_stop(monkeypatch):
    fake_brev(monkeypatch, ["RUNNING"], failing=True)
    report, code = stopper.stop_exact_instance("org", "abc", "name")
    assert code == 4 and report["status"] == "stop_not_confirmed" and "error" in report


def test_remote_scripts_substitute_literals():
    code = remote.render(remote.STATUS_SCRIPT, REMOTE="/home/ubuntu/workspace/run-a")
    assert "Path('/home/ubuntu/workspace/run-a')" in code
    compile(code, "status", "exec")
    start = remote.render(remote.START_SCRIPT, REMOTE="/r", ARCHIVE_SHA="a", LAUNCH_SHA="b", FILE_COUNT=3)
    assert "len(members) == 3" in start
    compile(start, "start", "exec")
    compile(remote.render(remote.ARCHIVE_SCRIPT, REMOTE="/r"), "archive", "exec")
