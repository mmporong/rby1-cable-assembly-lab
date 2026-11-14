import json
from pathlib import Path

import pytest

from rby1_cable_assembly.triage import export, summarize


@pytest.fixture
def recorded(tmp_path):
    run = tmp_path / "source"
    run.mkdir()
    report = {
        "schema_version": 1,
        "artifact_type": "height_case_zero_residual_rollout_with_physical_cable",
        "runtime_validated": True, "terminal_observed": True,
        "training_executed": False, "policy_checkpoint_loaded": False,
        "controller": "reference", "actual_control_steps": 21, "maximum_control_steps": 40,
        "height_case_task_success": False,
        "contact_thresholds_n": {"forbidden_contact_force_n": 1, "hard_contact_force_n": 25},
        "terminal_snapshot": {"independent_eval_valid": True, "independent_eval_success": False,
                              "termination_reason_code": 7, "terminal_mask": True},
        "terminal_evaluation": {"valid": True, "success": False, "terminal_mask": True,
            "termination_reason_code": 7, "termination_reason_by_code": {"7": "forbidden_contact"},
            "measurements": {"forbidden_contact_load_peak_n": 2.5}},
    }
    (run / "report.json").write_text(json.dumps(report))
    rows = [{"control_step": step, "phase_code": 3,
             "snapshot": {"forbidden_contact_load_n": force}} for step, force in [(10, 0), (20, 2)]]
    (run / "controller-samples.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    return run, report


def test_preserves_sparse_series_and_separate_terminal(recorded, tmp_path):
    run, _ = recorded
    out = tmp_path / "out"
    gate = export(run, out)
    telemetry = json.loads((out / "run/telemetry.json").read_text())
    assert gate["status"] == "eligible_failure"
    assert gate["terminal_in_samples"] is False
    assert telemetry["series"]["assembly/forbidden_contact_load_n"] == [0, 2]
    assert telemetry["series"]["terminal/forbidden_contact_load_peak_n"] == [2.5]
    assert "assembly/actual_depth_m" not in telemetry["series"]
    assert gate["sources"]["report.json"]["sha256"]
    with pytest.raises(FileExistsError):
        export(run, out)


@pytest.mark.parametrize("valid,success,expected", [(True, True, "no_intervention_success"),
    (False, False, "HOLD_invalid_or_incomplete"), (True, "false", "HOLD_invalid_or_incomplete")])
def test_gate_avoids_diagnosing_success_or_invalid(recorded, tmp_path, valid, success, expected):
    run, report = recorded
    report["terminal_evaluation"].update(valid=valid, success=success)
    report["terminal_snapshot"]["independent_eval_success"] = success
    report["height_case_task_success"] = success
    (run / "report.json").write_text(json.dumps(report))
    (run / "controller-samples.jsonl").unlink()
    out = tmp_path / "out"
    assert export(run, out)["status"] == expected
    assert not (out / "run").exists()


def test_rejects_nonfinite_and_duplicate_json(recorded, tmp_path):
    run, _ = recorded
    for raw in ['{"x":NaN}', '{"x":1,"x":2}']:
        (run / "report.json").write_text(raw)
        with pytest.raises(ValueError):
            export(run, tmp_path / "out")
        assert not (tmp_path / "out").exists()


def test_rejects_out_of_order_samples(recorded, tmp_path):
    run, _ = recorded
    path = run / "controller-samples.jsonl"
    path.write_text("\n".join(reversed(path.read_text().splitlines())))
    with pytest.raises(ValueError, match="increase"):
        export(run, tmp_path / "out")


@pytest.mark.parametrize("field", ["success", "mask", "height_success"])
def test_rejects_contradictory_terminal(recorded, tmp_path, field):
    run, report = recorded
    if field == "success":
        report["terminal_snapshot"]["independent_eval_success"] = True
    elif field == "mask":
        report["terminal_snapshot"]["terminal_mask"] = False
    else:
        report["height_case_task_success"] = True
    (run / "report.json").write_text(json.dumps(report))
    assert export(run, tmp_path / "out")["status"] == "HOLD_invalid_or_incomplete"
    assert not (tmp_path / "out/run").exists()


@pytest.mark.parametrize("n", [6, 278])
def test_summary_matches_extract_tb_window(n):
    values = list(range(n))
    width = max(1, n // 5)
    result = summarize(values)
    assert result["mean_first_20pct"] == sum(values[:width]) / width
    assert result["mean_last_20pct"] == sum(values[-width:]) / width
