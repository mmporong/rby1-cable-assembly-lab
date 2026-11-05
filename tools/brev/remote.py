#!/usr/bin/env python3
"""Upload, watch, and fetch one packet over the Brev SSH config. Run inside WSL."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
SCP = ["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]

START_SCRIPT = r"""from pathlib import Path
import hashlib, json, subprocess, tarfile
root = Path(REMOTE)
archive = root / 'upload.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA
with tarfile.open(archive) as stream:
    members = stream.getmembers()
    assert len(members) == FILE_COUNT
    assert all(m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in members)
    stream.extractall(root, filter='data')
assert hashlib.sha256((root / 'launch.json').read_bytes()).hexdigest() == LAUNCH_SHA
with (root / 'supervisor.log').open('x') as log:
    process = subprocess.Popen(['/usr/bin/python3', '-u', str(root / 'runner.py')], cwd=root,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print(json.dumps({'remote_job_root': str(root), 'supervisor_pid': process.pid, 'sha_verified': True}))
"""

STATUS_SCRIPT = r"""from pathlib import Path
import json
root = Path(REMOTE)
result = {}
for name in ['finished.json', 'final.json']:
    path = root / name
    if path.exists():
        result[name] = json.loads(path.read_text())
samples = root / 'height/controller-samples.jsonl'
if samples.exists():
    lines = samples.read_text().splitlines()
    result['sample_rows'] = len(lines)
    if lines:
        row = json.loads(lines[-1])
        snap = row.get('snapshot', {})
        result['last'] = {'step': row.get('control_step'), 'phase': row.get('phase_name'),
                          'reason': row.get('termination_reason'), 'grip': snap.get('grip_live'),
                          'forbidden_n': snap.get('forbidden_contact_load_n')}
for name in ['height.log', 'smoke.log', 'supervisor.log']:
    path = root / name
    if path.exists():
        result['tail_' + name] = path.read_text(errors='replace').splitlines()[-3:]
print(json.dumps(result))
"""

ARCHIVE_SCRIPT = r"""from pathlib import Path
import hashlib, json, subprocess, tarfile
root = Path(REMOTE)
assert (root / 'finished.json').exists(), 'run has not finished'
busy = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
assert not busy, 'GPU process still alive'
archive = root / 'results.tar.gz'
assert not archive.exists(), 'result archive already exists'
timeline = root / 'height/video/timeline.jsonl'
frames = [json.loads(line) for line in timeline.read_text().splitlines()] if timeline.exists() else []
keep = {}
if frames:
    for row in [frames[0], frames[-1]]:
        keep[Path(row['path']).name] = row
    for phase in ['pregrasp', 'close', 'check_lift', 'align', 'insert', 'abort']:
        found = next((row for row in frames if row['phase_name'] == phase), None)
        if found:
            keep[Path(found['path']).name] = found
(root / 'selected-frames-manifest.json').write_text(json.dumps(
    {'remote_raw_frames_retained': True, 'raw_frame_count': len(frames), 'selected_frames': list(keep.values())}, indent=2) + '\n')
def only_selected(member):
    parts = Path(member.name).parts
    if member.isfile() and parts[:3] == ('height', 'video', 'frames') and parts[-1] not in keep:
        return None
    return member
with tarfile.open(archive, 'x:gz') as stream:
    for name in ['selected-frames-manifest.json', 'height', 'smoke', 'height.log', 'smoke.log', 'height-exit.json',
                 'smoke-exit.json', 'final.json', 'finished.json', 'launch.json', 'physics-summary.json', 'supervisor.log']:
        path = root / name
        if path.exists():
            stream.add(path, arcname=name, filter=only_selected)
print(json.dumps({'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(), 'bytes': archive.stat().st_size, 'remote': str(archive)}))
"""


def render(script: str, **values: object) -> str:
    """Substitute literals only; every value is written as a Python repr."""

    for name, value in values.items():
        script = script.replace(name, repr(value))
    return script


def remote_python(host: str, code: str, timeout: int = 90) -> str:
    result = subprocess.run([*SSH, host, "python3 -"], input=code, text=True,
                            capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise SystemExit(result.stderr[-1500:] or f"ssh exit {result.returncode}")
    return result.stdout


def upload(args: argparse.Namespace) -> int:
    meta = json.loads((args.run_dir / "localpacket-sha.json").read_text(encoding="utf-8"))
    remote = meta["remote_job_root"]
    subprocess.run([*SSH, args.host, f"mkdir -m 700 {remote}"], check=True, timeout=40)
    subprocess.run([*SCP, str(args.run_dir / "upload.tar.gz"), f"{args.host}:{remote}/upload.tar.gz"],
                   check=True, timeout=120)
    code = render(START_SCRIPT, REMOTE=remote, ARCHIVE_SHA=meta["archive_sha256"],
                  LAUNCH_SHA=meta["launch_sha256"], FILE_COUNT=meta["file_count"])
    output = remote_python(args.host, code)
    (args.run_dir / "remote-start.json").write_text(output, encoding="utf-8")
    print(output)
    return 0


def status(args: argparse.Namespace) -> int:
    meta = json.loads((args.run_dir / "localpacket-sha.json").read_text(encoding="utf-8"))
    print(remote_python(args.host, render(STATUS_SCRIPT, REMOTE=meta["remote_job_root"]), timeout=40))
    return 0


def fetch(args: argparse.Namespace) -> int:
    meta = json.loads((args.run_dir / "localpacket-sha.json").read_text(encoding="utf-8"))
    result = json.loads(remote_python(args.host, render(ARCHIVE_SCRIPT, REMOTE=meta["remote_job_root"]), timeout=180))
    local = args.run_dir / "results.tar.gz"
    subprocess.run([*SCP, f"{args.host}:{result['remote']}", str(local)], check=True, timeout=600)
    if hashlib.sha256(local.read_bytes()).hexdigest() != result["sha256"]:
        raise SystemExit("downloaded result archive SHA mismatch")
    target = args.run_dir / "results"
    target.mkdir(exist_ok=False)
    with tarfile.open(local) as stream:
        members = stream.getmembers()
        if any(Path(m.name).is_absolute() or ".." in Path(m.name).parts or m.issym() or m.islnk() for m in members):
            raise SystemExit("unsafe result archive")
        stream.extractall(target, filter="data")
    (args.run_dir / "result-archive-metadata.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print((target / "final.json").read_text(encoding="utf-8"))
    return 0


def main(argv: list[str] | None = None) -> int:
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("command", choices=("upload", "status", "fetch"))
    root.add_argument("--run-dir", type=Path, required=True)
    root.add_argument("--host", required=True)
    args = root.parse_args(argv)
    return {"upload": upload, "status": status, "fetch": fetch}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
