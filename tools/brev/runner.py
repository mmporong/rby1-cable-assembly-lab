"""Remote supervisor for one bounded Isaac job. Runs from the extracted packet."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback

ROOT = Path(__file__).resolve().parent
EXIT_MARGIN_S = 75
MIN_RUNTIME_S = 120


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def environment(spec):
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PYTHONPATH=str(ROOT / "src"),
               PYTHONDONTWRITEBYTECODE="1", **spec["env"])
    env.pop("PYTHONOPTIMIZE", None)
    return env


def verify_packet(spec):
    for name, expected in spec["packet_sha256"].items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        assert actual == expected, name
    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()
    assert not busy, "GPU already has compute processes"


def runtime_budget(spec, now=None):
    now = now or datetime.now(timezone.utc)
    deadline = datetime.fromisoformat(spec["deadline_utc"])
    seconds = min(spec["max_runtime_s"], int((deadline - now).total_seconds()) - EXIT_MARGIN_S)
    assert seconds > MIN_RUNTIME_S, "deadline leaves too little runtime"
    return seconds


def height_command(spec):
    command = [spec["python"], "-u", str(ROOT / "bootstrap.py"),
               "--source-root", spec["source_root"],
               "--layout-config", str(ROOT / "configs/task.json"),
               "--case-id", spec["case_id"], "--split", spec["split"],
               "--output-dir", str(ROOT / "height"),
               "--max-control-steps", str(spec["max_control_steps"]),
               "--sample-every", str(spec["sample_every"]),
               "--cable-mode", spec["cable_mode"],
               "--deadline-utc", spec["deadline_utc"], "--device", "cuda:0"]
    if spec["record_video"]:
        command += ["--record-video", "--render-every", str(spec["render_every"]),
                    "--video-resolution", spec["video_resolution"],
                    "--video-fps", str(spec["video_fps"])]
    if spec["video_presentation"]:
        command.append("--video-presentation")
    return command


def smoke_command(spec):
    return [spec["python"], "-u", "-m", "rby1_cable_assembly.smoke",
            "--output-dir", str(ROOT / "smoke"),
            "--deadline-utc", spec["deadline_utc"], "--device", "cuda:0"]


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def physics_summary(samples):
    """Summarize measured cable contact; an empty list stays visibly empty."""

    if not samples:
        return {"sample_count": 0, "floor_contact_sample_count": 0}
    contacts = [row for row in samples if row.get("floor_contact_link_count", 0) > 0]
    return {
        "sample_count": len(samples),
        "floor_contact_sample_count": len(contacts),
        "last_floor_contact_step": contacts[-1]["control_step"] if contacts else None,
        "max_floor_contact_link_count": max(row.get("floor_contact_link_count", 0) for row in samples),
        "floor_force_peak_n": max(row.get("floor_contact_total_normal_force_n", 0.0) for row in samples),
        "minimum_capsule_bottom_z_m": min(row["lowest_point_z_m"] for row in samples),
        "max_joint_gap_m": max(row["max_joint_anchor_gap_m"] for row in samples),
    }


def summarize_height():
    report_path = ROOT / "height/report.json"
    report = json.loads(report_path.read_text())
    cable_path = ROOT / "height/cable-samples.jsonl"
    summary = physics_summary(jsonl(cable_path)) if cable_path.exists() else None
    write("physics-summary.json", summary)
    return {
        "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "height_case_task_success": report.get("height_case_task_success"),
        "terminal_observed": report.get("terminal_observed"),
        "physics_summary": summary,
    }


def summarize_smoke():
    report = json.loads((ROOT / "smoke/report.json").read_text())
    return {"passed": report.get("passed"),
            "physics_coupling_verified_by_smoke": report.get("physics_coupling_verified_by_smoke")}


def main():
    exit_code = 1
    try:
        spec = json.loads((ROOT / "launch.json").read_text())
        verify_packet(spec)
        seconds = runtime_budget(spec)
        height = spec["mode"] == "height"
        command = height_command(spec) if height else smoke_command(spec)
        name = spec["mode"]
        with (ROOT / f"{name}.log").open("x") as log:
            result = subprocess.run(
                ["/usr/bin/timeout", "--signal=TERM", "--kill-after=20s", f"{seconds}s", *command],
                env=environment(spec), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            )
        write(f"{name}-exit.json", {"exit_code": result.returncode})
        assert result.returncode == 0, f"runtime exit {result.returncode}"
        details = summarize_height() if height else summarize_smoke()
        write("final.json", {"status": "completed", "mode": name, "scope": "single_bounded_run",
                             "new_training": False, **details})
        exit_code = 0
    except BaseException as error:
        traceback.print_exc()
        write("final.json", {"status": "invalid", "error_type": type(error).__name__, "error": str(error)})
    finally:
        write("finished.json", {"utc": datetime.now(timezone.utc).isoformat(), "exit_code": exit_code})
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
