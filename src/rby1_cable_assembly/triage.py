"""실제 height 실행 기록을 RL Triage의 단일 실행 입력으로 변환한다.

모델 호출·제어 변경·시뮬레이션 실행은 하지 않는다. 성공/무효 실행은
진단 입력을 만들지 않고 gate.json만 기록한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


METRICS = (
    "actual_depth_m", "actual_lateral_error_m", "actual_orientation_error_rad",
    "forbidden_contact_load_n", "forbidden_contact_load_peak_n",
    "grip_contact_force_peak_n", "insertion_contact_load_n",
)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def write(path: Path, value: dict) -> str:
    raw = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    return sha(raw)


def decode(raw: bytes):
    def reject(value):
        raise ValueError(f"nonfinite JSON: {value}")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(raw, parse_constant=reject, object_pairs_hook=unique)


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("metric must be a finite number")
    return value


def summarize(values: list) -> dict:
    count = max(1, len(values) // 5)
    return {"n": len(values), "first": values[0], "last": values[-1],
            "min": min(values), "max": max(values),
            "mean_first_20pct": sum(values[:count]) / count,
            "mean_last_20pct": sum(values[-count:]) / count}


def export(run_dir: Path, out: Path) -> dict:
    run_dir = run_dir.resolve(strict=True)
    out = out.resolve()
    if out == run_dir or run_dir in out.parents or out in run_dir.parents:
        raise ValueError("input/output directories must not overlap")
    if out.exists():
        raise FileExistsError(out)
    sources = {}
    def read(name):
        path = run_dir / name
        if path.is_symlink() or path.resolve().parent != run_dir:
            raise ValueError("linked input is not supported")
        raw = path.read_bytes()
        sources[name] = {"sha256": sha(raw), "bytes": len(raw)}
        return raw

    report = decode(read("report.json"))
    if (report.get("schema_version") != 1 or report.get("artifact_type") !=
            "height_case_zero_residual_rollout_with_physical_cable"):
        raise ValueError("unsupported RBY1 report schema")
    evaluation = report.get("terminal_evaluation") or {}
    gate = {"schema": "rby1_triage_export_v1", "sources": sources,
            "model_calls": 0, "correction_applied": False,
            "policy_recovery_verified": False, "new_simulation_executed": False,
            "evaluation_scope": "retrospective_development_only"}
    terminal = report.get("terminal_snapshot") or {}
    valid = (report.get("runtime_validated") is True and report.get("terminal_observed") is True
             and evaluation.get("valid") is True and evaluation.get("terminal_mask") is True
             and type(evaluation.get("success")) is bool
             and terminal.get("terminal_mask") is True
             and terminal.get("independent_eval_valid") is True
             and terminal.get("independent_eval_success") is evaluation.get("success")
             and report.get("height_case_task_success") is evaluation.get("success")
             and terminal.get("termination_reason_code") == evaluation.get("termination_reason_code"))
    status = "eligible_failure" if valid else "HOLD_invalid_or_incomplete"
    if valid and evaluation["success"]:
        status = "no_intervention_success"
    if report.get("training_executed") is not False or report.get("policy_checkpoint_loaded") is not False:
        status = "HOLD_unsupported_controller"
    gate["status"] = status
    if status != "eligible_failure":
        out.mkdir(parents=True)
        write(out / "gate.json", gate)
        return gate

    rows = [decode(line) for line in read("controller-samples.jsonl").splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty controller samples")
    steps = [number(row["control_step"]) for row in rows]
    if any(a >= b for a, b in zip(steps, steps[1:])):
        raise ValueError("control steps must increase")
    terminal_step = number(report["actual_control_steps"])
    if steps[-1] > terminal_step:
        raise ValueError("sample extends beyond terminal step")
    terminal = report["terminal_snapshot"]
    if (terminal.get("independent_eval_success") is not False
            or terminal.get("independent_eval_valid") is not True
            or terminal.get("termination_reason_code") != evaluation.get("termination_reason_code")):
        raise ValueError("terminal snapshot/evaluation mismatch")
    series = {"timeline/control_step": steps}
    for key in METRICS:
        values = []
        for row in rows:
            snapshot = row["snapshot"]
            value = snapshot.get(key, snapshot.get("evaluation", {}).get(key))
            if value is not None:
                values.append(number(value))
        # 결측을 0으로 채우지 않으며 부분 series는 내보내지 않는다.
        if len(values) == len(rows):
            series[f"assembly/{key}"] = values
    series["timeline/phase_code"] = [number(row["phase_code"]) for row in rows]
    for key in METRICS:
        value = evaluation.get("measurements", {}).get(key)
        if value is not None:
            series[f"terminal/{key}"] = [number(value)]
    if not any(key.startswith("assembly/") for key in series):
        raise ValueError("no usable assembly telemetry")
    reason_code = evaluation["termination_reason_code"]
    reason = evaluation["termination_reason_by_code"][str(reason_code)]
    configuration = {"task": {"name": "RBY1-Cable-Assembly", "training_executed": False,
        "policy_checkpoint_loaded": False, "controller": report["controller"],
        "termination_reason": reason, "evaluation_valid": True, "evaluation_success": False,
        "maximum_control_steps": number(report["maximum_control_steps"]),
        "actual_control_steps": terminal_step,
        "forbidden_contact_force_n": number(report["contact_thresholds_n"]["forbidden_contact_force_n"]),
        "hard_contact_force_n": number(report["contact_thresholds_n"]["hard_contact_force_n"]),
        "sample_period_note": "Sparse controller samples, not a full contact event trace",
        "source_report_sha256": sources["report.json"]["sha256"],
        "source_samples_sha256": sources["controller-samples.jsonl"]["sha256"]}}
    out.mkdir(parents=True)
    packet = out / "run"
    packet.mkdir()
    telemetry_sha = write(packet / "telemetry.json", {
        "summary": {key: summarize(values) for key, values in series.items()}, "series": series})
    configuration_sha = write(packet / "configuration.json", configuration)
    write(packet / "context.json", {"schema": "single_run_context_v1",
        "telemetry_sha256": telemetry_sha, "configuration_sha256": configuration_sha,
        "facts": [{"id": key, "path": ["task", key]} for key in configuration["task"]]})
    write(out / "task-context.json", {"schema": "nemotron35_task_context_v1",
        "task": "RBY1-Cable-Assembly", "observed_problem": (
            "Retrospective out-of-domain transfer test: a fixed-base bimanual cable assembly "
            "reference controller failed. This is NOT reinforcement learning; no optimizer, "
            "reward or trained policy exists. Units are in metric tag suffixes. Phase codes: "
            "0 pregrasp, 1 close, 2 check_lift, 3 align, 4 insert, 5 retract, 6 done, 7 abort. "
            "Recorded termination: " + reason + ". Sparse samples are not full-rate event counts. "
            "Source code and prior human diagnoses are withheld. No repair or recovery is verified.")})
    gate.update(telemetry_sha256=telemetry_sha, sample_count=len(rows),
                terminal_step=terminal_step, sample_last_step=steps[-1],
                terminal_in_samples=steps[-1] == terminal_step)
    write(out / "gate.json", gate)
    return gate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(export(args.run_dir, args.out), ensure_ascii=False))


if __name__ == "__main__":
    main()
