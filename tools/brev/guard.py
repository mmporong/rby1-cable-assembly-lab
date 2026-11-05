#!/usr/bin/env python3
"""Arm, inspect, or clear a local systemd stop timer for exactly one Brev instance.

Run this inside WSL. The timer lives on the control machine, so it still fires
when the remote job hangs, but it needs the PC, WSL, and Brev login to stay up.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

HELPER = Path(__file__).resolve().with_name("stop_exact_instance.py")
STOP_GRACE_S = 180


def systemd_run_command(
    unit: str,
    delay_s: int,
    org: str,
    instance_id: str,
    instance_name: str,
    path_prefix: str,
) -> list[str]:
    return [
        "systemd-run", "--user", f"--unit={unit}", f"--on-active={delay_s}s",
        "--timer-property=AccuracySec=1s", "--timer-property=RandomizedDelaySec=0",
        "--property=Type=oneshot", "--property=TimeoutStartSec=240s",
        "--property=Restart=on-failure", "--property=RestartSec=30s",
        "--property=StartLimitIntervalSec=900", "--property=StartLimitBurst=3",
        f"--property=Environment=PATH={path_prefix}:/usr/local/bin:/usr/bin:/bin",
        "/usr/bin/python3", str(HELPER),
        "--org", org, "--instance-id", instance_id, "--instance-name", instance_name,
    ]


def deadlines(armed_at: datetime, delay_s: int) -> dict[str, str]:
    """Jobs must end before the stop fires, leaving time to fetch results."""

    if delay_s <= STOP_GRACE_S:
        raise ValueError(f"guard delay must exceed {STOP_GRACE_S} seconds")
    stop_at = armed_at + timedelta(seconds=delay_s)
    return {
        "job_deadline_utc": (stop_at - timedelta(seconds=STOP_GRACE_S)).isoformat(),
        "stop_deadline_utc": stop_at.isoformat(),
    }


def _systemctl(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["systemctl", "--user", *arguments], capture_output=True, text=True, timeout=30, check=False
    )


def timer_state(unit: str) -> str:
    return _systemctl(
        "show", f"{unit}.timer", "--property=LoadState,ActiveState,SubState"
    ).stdout.strip()


def arm(args: argparse.Namespace) -> int:
    state = timer_state(args.unit)
    if "ActiveState=active" in state or "ActiveState=activating" in state:
        raise SystemExit(f"timer already active: {args.unit}")
    path_prefix = args.path_prefix or str(Path.home() / ".local/bin")
    armed_at = datetime.now(timezone.utc)
    limits = deadlines(armed_at, args.delay_s)
    command = systemd_run_command(
        args.unit, args.delay_s, args.org, args.instance_id, args.instance_name, path_prefix
    )
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
    armed_state = timer_state(args.unit)
    if "ActiveState=active" not in armed_state:
        raise SystemExit(f"timer did not activate: {armed_state}")
    record = {
        "unit": args.unit, "org": args.org, "instance_id": args.instance_id,
        "instance_name": args.instance_name, "armed_at_utc": armed_at.isoformat(),
        "delay_s": args.delay_s, **limits,
    }
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        with args.record.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
    print(json.dumps(record))
    return 0


def status(args: argparse.Namespace) -> int:
    print(timer_state(args.unit).replace("\n", " "))
    return 0


def disarm(args: argparse.Namespace) -> int:
    # The service unit exists only after the timer fired, so "not loaded" is fine.
    _systemctl("stop", f"{args.unit}.timer")
    _systemctl("stop", f"{args.unit}.service")
    state = timer_state(args.unit)
    cleared = "ActiveState=active" not in state and "ActiveState=activating" not in state
    print(json.dumps({"unit": args.unit, "cleared": cleared}))
    return 0 if cleared else 1


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    arming = commands.add_parser("arm")
    arming.add_argument("--unit", required=True)
    arming.add_argument("--delay-s", type=int, required=True)
    arming.add_argument("--org", required=True)
    arming.add_argument("--instance-id", required=True)
    arming.add_argument("--instance-name", required=True)
    arming.add_argument("--record", type=Path)
    arming.add_argument("--path-prefix", help="PATH entry that holds the brev binary")
    arming.set_defaults(handler=arm)
    for name, handler in (("status", status), ("disarm", disarm)):
        command = commands.add_parser(name)
        command.add_argument("--unit", required=True)
        command.set_defaults(handler=handler)
    return root


def main(argv: list[str] | None = None) -> int:
    if os.name != "posix":
        raise SystemExit("guard.py must run inside WSL or Linux")
    args = parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
