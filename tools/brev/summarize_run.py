#!/usr/bin/env python3
"""Print a phase timeline and terminal measurements for one fetched height run."""

from __future__ import annotations

import json
from pathlib import Path
import sys


def jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def phase_spans(rows: list[dict]) -> list[dict]:
    """Collapse samples into contiguous phase runs, so retries stay visible."""

    spans: list[dict] = []
    for row in rows:
        name = row["phase_name"]
        if spans and spans[-1]["phase"] == name:
            spans[-1]["last_step"] = row["control_step"]
        else:
            spans.append({"phase": name, "first_step": row["control_step"], "last_step": row["control_step"]})
    return spans


def contact_by_phase(controller: list[dict], cable: list[dict]) -> dict[str, dict]:
    phase_of = {row["control_step"]: row["phase_name"] for row in controller}
    result: dict[str, dict] = {}
    for row in cable:
        phase = phase_of.get(row["control_step"])
        if phase is None:
            continue
        entry = result.setdefault(phase, {"samples": 0, "contact_samples": 0, "max_links": 0, "peak_n": 0.0})
        entry["samples"] += 1
        links = row.get("floor_contact_link_count", 0)
        entry["contact_samples"] += 1 if links > 0 else 0
        entry["max_links"] = max(entry["max_links"], links)
        entry["peak_n"] = max(entry["peak_n"], row.get("floor_contact_total_normal_force_n", 0.0))
    return result


def lift_summary(rows: list[dict]) -> dict:
    """Object height rise from the first sample; order is socket, then plug."""

    if not rows:
        return {}
    first = rows[0]["snapshot"]["object_poses_world_wxyz"][0]
    peak = [0.0, 0.0]
    for row in rows:
        poses = row["snapshot"]["object_poses_world_wxyz"][0]
        for index in (0, 1):
            peak[index] = max(peak[index], poses[index][2] - first[index][2])
    return {"socket_max_rise_m": peak[0], "plug_max_rise_m": peak[1]}


def summarize(root: Path) -> dict:
    height = root / "height"
    report = json.loads((height / "report.json").read_text(encoding="utf-8"))
    controller = jsonl(height / "controller-samples.jsonl")
    cable = jsonl(height / "cable-samples.jsonl")
    terminal = report.get("terminal_snapshot") or {}
    evaluation = report.get("terminal_evaluation") or {}
    names = evaluation.get("termination_reason_by_code") or terminal.get("termination_reason_by_code") or {}
    code = evaluation.get("termination_reason_code")
    return {
        "case": report.get("height_case", {}).get("case_id"),
        "steps": report.get("actual_control_steps"),
        "sim_time_s": terminal.get("timestamp_s"),
        "success": report.get("height_case_task_success"),
        "eval_valid": evaluation.get("valid"),
        "termination": names.get(str(code), code),
        "retry_count": terminal.get("retry_count"),
        "phases": phase_spans(controller),
        "floor_contact_by_phase": contact_by_phase(controller, cable),
        "lift": lift_summary(controller),
        "grip_proven": terminal.get("grip_proven"),
        "grip_live": terminal.get("grip_live"),
        "forbidden_peak_n": terminal.get("forbidden_contact_load_peak_n"),
        "grip_force_peak_n": terminal.get("grip_contact_force_peak_n"),
        "depth_m": evaluation.get("actual_depth_m"),
        "lateral_m": evaluation.get("actual_lateral_error_m"),
        "orientation_rad": evaluation.get("actual_orientation_error_rad"),
    }


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        raise SystemExit("usage: summarize_run.py <results-dir>")
    print(json.dumps(summarize(Path(args[0])), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
