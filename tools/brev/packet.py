#!/usr/bin/env python3
"""Build an immutable, SHA-pinned run packet for one remote Isaac job."""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tarfile

REPO = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
RUNTIME_ROOT = "/home/ubuntu/workspace/rby1-g2-20261031"
REMOTE_PARENT = "/home/ubuntu/workspace"
CRUSOE_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_CORETYPE": "Zen",
    "NPY_DISABLE_CPU_FEATURES": "AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_commit() -> dict[str, object]:
    head = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(REPO), "status", "--porcelain", "--", "src", "configs", "tools"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {"head": head, "tree_dirty": bool(dirty)}


def copy_sources(packet: Path) -> None:
    for sub in ("src/rby1_cable_assembly", "configs"):
        for path in sorted((REPO / sub).iterdir()):
            if path.is_file():
                target = packet / sub / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
    for name in ("runner.py", "bootstrap.py"):
        (packet / name).write_bytes((TOOLS / name).read_bytes())


def load_override(value: str | None) -> dict | None:
    """Read inline JSON, or a repository-relative file when given as @path."""

    if not value:
        return None
    if value.startswith("@"):
        return json.loads((REPO / value[1:]).read_text(encoding="utf-8"))
    return json.loads(value)


def with_case_postures(override: dict | None, path: str, case_id: str) -> dict:
    """Add the postures designed for one case to the shared override."""

    postures = json.loads((REPO / path).read_text(encoding="utf-8"))
    if case_id not in postures:
        raise SystemExit(f"no designed posture for case {case_id}")
    merged = json.loads(json.dumps(override or {}))
    height_ik = merged.setdefault("height_ik", {})
    for key in ("preferred_joint_overrides_rad", "align_preferred_joint_overrides_rad"):
        height_ik[key] = postures[case_id][key]
    return merged


def normalized_deadline(value: str) -> str:
    """Spell UTC as +00:00: the runtime's Python 3.10 cannot parse a Z suffix."""

    return value[:-1] + "+00:00" if value.endswith("Z") else value


def apply_task_override(packet: Path, override: dict) -> None:
    """Change only this packet's copy; the repository config stays the baseline."""

    path = packet / "configs/task.json"
    task = json.loads(path.read_text(encoding="utf-8"))
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(task.get(key), dict):
            task[key].update(value)
        else:
            task[key] = value
    path.write_text(json.dumps(task, indent=2) + "\n", encoding="utf-8")


def listing(packet: Path) -> list[str]:
    return sorted(p.relative_to(packet).as_posix() for p in packet.rglob("*") if p.is_file())


def write_archive(packet: Path, archive: Path) -> None:
    """Fixed order and zeroed metadata keep equal packets byte-comparable."""

    with tarfile.open(archive, "x:gz") as stream:
        for name in listing(packet):
            info = tarfile.TarInfo(name)
            data = (packet / name).read_bytes()
            info.size = len(data)
            info.mode = 0o644
            info.mtime = 0
            stream.addfile(info, BytesIO(data))


def build(args: argparse.Namespace) -> dict[str, object]:
    run_dir = args.evidence_root / args.run_id
    packet = run_dir / "packet"
    if run_dir.exists():
        raise SystemExit(f"run directory already exists: {run_dir}")
    commit = repo_commit()
    if commit["tree_dirty"] and not args.allow_dirty:
        raise SystemExit("src, configs, or tools have uncommitted changes")
    packet.mkdir(parents=True)
    copy_sources(packet)
    override = load_override(args.task_override)
    if args.case_postures:
        override = with_case_postures(override, args.case_postures, args.case_id)
    if override:
        apply_task_override(packet, override)
    spec = {
        "run_id": args.run_id,
        "mode": args.mode,
        "case_id": args.case_id,
        "split": args.split,
        **({"device": args.device} if args.device else {}),
        "deadline_utc": normalized_deadline(args.deadline_utc),
        "max_runtime_s": args.max_runtime_s,
        "runtime_root": args.runtime_root,
        "python": f"{args.runtime_root}/.venv-isaac/bin/python",
        "source_root": args.source_root or f"{args.runtime_root}/runtime-104721a",
        "env": CRUSOE_ENV,
        "max_control_steps": args.max_control_steps,
        "sample_every": args.sample_every,
        "record_video": not args.no_video,
        "video_presentation": not args.no_video,
        "render_every": args.render_every,
        "video_resolution": args.video_resolution,
        "video_fps": args.video_fps,
        "cable_mode": args.cable_mode,
        "task_override": override,
        "allow_busy_gpu": args.allow_busy_gpu,
        "repo_commit": commit,
        "packet_sha256": {name: sha256(packet / name) for name in listing(packet)},
    }
    (packet / "launch.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    archive = run_dir / "upload.tar.gz"
    write_archive(packet, archive)
    meta = {
        "run_id": args.run_id,
        "remote_job_root": f"{REMOTE_PARENT}/{args.run_id}",
        "archive_sha256": sha256(archive),
        "launch_sha256": sha256(packet / "launch.json"),
        "file_count": len(listing(packet)),
    }
    (run_dir / "localpacket-sha.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--run-id", required=True)
    root.add_argument("--mode", choices=("height", "smoke"), default="height")
    root.add_argument("--case-id", default="height-bb6bd295ea715557")
    root.add_argument("--split", choices=("train", "dev", "eval"), default="train")
    root.add_argument("--deadline-utc", required=True)
    root.add_argument("--max-runtime-s", type=int, default=1800)
    root.add_argument("--runtime-root", default=RUNTIME_ROOT)
    root.add_argument("--source-root")
    root.add_argument("--max-control-steps", type=int, default=3600)
    root.add_argument("--sample-every", type=int, default=5)
    root.add_argument("--no-video", action="store_true")
    root.add_argument("--render-every", type=int, default=15)
    root.add_argument("--video-resolution", default="1920x1080")
    root.add_argument("--video-fps", type=int, default=30)
    root.add_argument("--cable-mode", choices=("physical", "none"), default="physical")
    root.add_argument("--task-override", help="JSON or @file merged into this packet's configs/task.json")
    root.add_argument("--case-postures", help="repository-relative JSON of postures keyed by case id")
    root.add_argument("--device", help="simulation device; the runner's default when omitted")
    root.add_argument("--allow-busy-gpu", action="store_true", help="run alongside another job")
    root.add_argument("--allow-dirty", action="store_true")
    root.add_argument("--evidence-root", type=Path, default=REPO / ".omx" / "evidence")
    return root


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(build(parser().parse_args(argv))))
    return 0


if __name__ == "__main__":
    sys.exit(main())

