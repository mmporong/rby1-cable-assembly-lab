from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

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
