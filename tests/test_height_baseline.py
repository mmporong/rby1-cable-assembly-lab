from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rby1_cable_assembly import height_baseline
from rby1_cable_assembly.assets import file_sha256
from rby1_cable_assembly.height_baseline import (
    rewrite_height_report,
    verified_file_provenance,
)


def _case():
    return SimpleNamespace(
        case_id="height-example",
        split="train",
        plug_support_top_world_m=(0.4, -0.24, 0.68),
        adapter_support_top_world_m=(0.4, 0.24, 0.72),
        assembly_frame_origin_world_m=(0.4, 0.0, 0.9),
        pregrasp_clearance_m=0.1,
    )


def test_verified_file_provenance_uses_post_rollout_hash(tmp_path: Path):
    path = tmp_path / "input.json"
    path.write_text("{}\n", encoding="utf-8")
    before = file_sha256(path)
    result = verified_file_provenance(path, before, "input")
    assert result == {
        "path": str(path.resolve()),
        "sha256_before": before,
        "sha256_after": before,
        "immutable": True,
    }
    path.write_text('{"changed": true}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed during"):
        verified_file_provenance(path, before, "input")


def test_height_report_records_layout_provenance_under_source(tmp_path: Path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "cable_mode": "physical",
                "nominal_controller_task_success": False,
                "physical_cable": {},
                "source": {"root": "/frozen"},
            }
        ),
        encoding="utf-8",
    )
    layout = {
        "path": str((tmp_path / "layout.json").resolve()),
        "sha256_before": "a" * 64,
        "sha256_after": "a" * 64,
        "immutable": True,
    }
    rewrite_height_report(
        path,
        _case(),
        tmp_path / "layout.json",
        {
            "scene": {},
            "controller": {},
            "overrides": {},
            "layout_config": layout,
        },
    )
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["source"]["root"] == "/frozen"
    assert report["source"]["layout_config_path"] == layout["path"]
    assert report["source"]["layout_config_sha256_before"] == layout["sha256_before"]
    assert report["source"]["layout_config_sha256_after"] == layout["sha256_after"]
    assert report["source"]["layout_config_immutable"] is True


def test_height_presentation_cli_defaults_to_1080p(monkeypatch, tmp_path: Path):
    args = height_baseline._arguments([
        "--source-root", str(tmp_path),
        "--layout-config", str(tmp_path / "layout.json"),
        "--output-dir", str(tmp_path / "out"),
        "--record-video", "--video-presentation",
    ])
    assert args.record_video
    assert args.video_presentation
    assert args.video_resolution == "1920x1080"


def test_height_presentation_cli_requires_video_recorder(tmp_path: Path):
    with pytest.raises(SystemExit):
        height_baseline._arguments([
            "--source-root", str(tmp_path),
            "--layout-config", str(tmp_path / "layout.json"),
            "--output-dir", str(tmp_path / "out"),
            "--video-presentation",
        ])
