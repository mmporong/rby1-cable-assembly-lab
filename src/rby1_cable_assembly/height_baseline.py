"""Run one validated height case with physical cable and zero residual actions."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

from . import baseline
from .assets import file_sha256
from .height_controller import make_height_controller_env_type
from .stability_source import (
    POSE_DIFFERENCE,
    StabilityTrace,
    make_pose_difference_evaluator,
    stability_velocity_source,
)

ARTIFACT_TYPE = "height_case_zero_residual_rollout_with_physical_cable"
NO_CABLE_ARTIFACT_TYPE = "height_case_zero_residual_rollout_without_physical_cable"


def _arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--layout-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case-id")
    selection.add_argument("--case-index", type=int)
    parser.add_argument("--split", choices=("train", "dev", "eval"), default="train")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--deadline-utc", type=baseline._deadline)
    parser.add_argument("--max-control-steps", type=int)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--cable-mode", choices=("physical", "none"), default="physical")
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-presentation", action="store_true")
    parser.add_argument("--render-every", type=int, default=10)
    parser.add_argument(
        "--video-resolution",
        choices=tuple(baseline.VIDEO_RESOLUTIONS),
    )
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument("--require-success", action="store_true")
    args = parser.parse_args(argv)
    if args.case_index is not None and args.case_index < 0:
        parser.error("--case-index must be non-negative")
    if args.case_id is None and args.case_index is None:
        args.case_index = 0
    for name in ("max_control_steps", "sample_every", "render_every", "video_fps"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.video_presentation and not args.record_video:
        parser.error("--video-presentation requires --record-video")
    if args.video_resolution is None:
        args.video_resolution = (
            "1920x1080" if args.video_presentation else "960x540"
        )
    # The reused frozen runner accepts this field but never selects another mode.
    args.height_mode = "nominal"
    return args


def case_report(case: Any) -> dict[str, Any]:
    """Normalize the immutable case identity and all three world-space heights."""

    return {
        "case_id": str(case.case_id),
        "split": str(case.split),
        "plug_support_top_world_m": list(case.plug_support_top_world_m),
        "adapter_support_top_world_m": list(case.adapter_support_top_world_m),
        "assembly_frame_origin_world_m": list(case.assembly_frame_origin_world_m),
        "pregrasp_clearance_m": float(case.pregrasp_clearance_m),
    }


def verified_file_provenance(path: str | Path, before: str, label: str) -> dict[str, Any]:
    """Re-hash one input after rollout and fail before reporting any mutation."""

    resolved = Path(path).expanduser().resolve(strict=True)
    after = file_sha256(resolved)
    if after != before:
        raise RuntimeError(f"{label} changed during the height rollout")
    return {
        "path": str(resolved),
        "sha256_before": before,
        "sha256_after": after,
        "immutable": True,
    }


def rewrite_height_report(
    path: Path,
    case: Any,
    layout_config: Path,
    runtime_reports: dict[str, Any],
) -> None:
    """Replace nominal-only claims after the shared recorder closes successfully."""

    report = json.loads(path.read_text(encoding="utf-8"))
    completed = bool(report.get("nominal_controller_task_success"))
    physical = report.get("physical_cable")
    if isinstance(physical, dict):
        physical["condition"] = "selected_height_case_physical_cable"
    source = report.setdefault("source", {})
    if not isinstance(source, dict):
        raise TypeError("shared baseline report omitted source provenance")
    layout_provenance = runtime_reports.get("layout_config")
    if layout_provenance is not None:
        source.update(
            {
                "layout_config_path": layout_provenance["path"],
                "layout_config_sha256_before": layout_provenance["sha256_before"],
                "layout_config_sha256_after": layout_provenance["sha256_after"],
                "layout_config_immutable": layout_provenance["immutable"],
            }
        )
    report.update(
        {
            "artifact_type": (
                ARTIFACT_TYPE if report.get("cable_mode") == "physical" else NO_CABLE_ARTIFACT_TYPE
            ),
            "condition": "selected_height_case_zero_residual_reference_controller",
            "controller": "coupled_20dof_dls_pregrasp_through_align_then_frozen_insert",
            "height_variation_executed": True,
            "height_case": case_report(case),
            "layout_config": str(layout_config),
            "runtime_scene": runtime_reports["scene"],
            "runtime_height_controller": runtime_reports["controller"],
            "runtime_height_overlay": runtime_reports["overrides"],
            "runtime_stability_evaluation": runtime_reports.get("stability"),
            "nominal_controller_task_success": None,
            "height_case_task_success": completed,
            "full_height_varying_task_success": None,
            "pickup_schedule": "simultaneous_bimanual_first_mvp",
            "sequential_right_then_left_pickup_implemented": False,
            "training_executed": False,
            "policy_checkpoint_loaded": False,
            "pose_or_velocity_writes_outside_reset": False,
            "fake_attachment": False,
            "limitations": [
                "one selected height case per independent process and report",
                (
                    "simultaneous bimanual pickup; sequential right-then-left "
                    "pickup is not implemented"
                ),
                "not a trained-policy evaluation",
                (
                    "cable parameters are uncalibrated simulation assumptions"
                    if report.get("cable_mode") == "physical"
                    else "no physical cable was authored; this is a controller-only comparison"
                ),
            ],
        }
    )
    baseline._write_json(path, report)


def _run(
    args: argparse.Namespace,
    source_root: Path,
    task_path: Path,
    task: dict[str, Any],
    case: Any,
) -> int:
    """Compose height overrides around the unchanged frozen loader and recorder."""

    source_src = source_root / "src"
    sys.path.insert(0, str(source_src))
    try:
        import rby1_assembly.rj45_env as source_rj45_env
    finally:
        sys.path.remove(str(source_src))

    from .height_scene import make_height_scene_env_type
    from .height_task import apply_case_overrides, derive_case_overrides

    original_configure = source_rj45_env.configure_rj45_task
    original_stability = source_rj45_env.evaluate_mating_stability_samples
    velocity_source = stability_velocity_source(case.connector)
    stability_trace = StabilityTrace()
    configured_once = False
    runtime_reports: dict[str, Any] = {}
    layout_path = args.layout_config.expanduser().resolve(strict=True)
    layout_sha256_before = file_sha256(layout_path)

    def configure_height_case(cfg, loaded_task, project):
        nonlocal configured_once
        if configured_once:
            raise RuntimeError("height case runtime may be configured only once")
        # Frozen hash and generated-asset verification occur inside this call,
        # before the allowed in-memory case override is applied.
        configured_type = original_configure(cfg, loaded_task, project)
        overrides = derive_case_overrides(case, loaded_task)
        applied = apply_case_overrides(cfg, loaded_task, overrides)
        if applied is not loaded_task or cfg.rj45_task is not loaded_task:
            raise RuntimeError("height overrides must preserve the configured task mapping")
        configured_once = True
        runtime_reports["overrides"] = overrides
        if velocity_source == POSE_DIFFERENCE:
            physics_dt_s = float(cfg.sim.dt)
            source_rj45_env.evaluate_mating_stability_samples = make_pose_difference_evaluator(
                original_stability, physics_dt_s, stability_trace
            )
            runtime_reports["stability_dt_s"] = physics_dt_s
        scene_type = make_height_scene_env_type(configured_type, case)
        controller_type = make_height_controller_env_type(scene_type)

        class ReportedHeightEnv(controller_type):
            def __init__(self, runtime_cfg, render_mode=None, **kwargs):
                super().__init__(runtime_cfg, render_mode, **kwargs)
                runtime_reports["scene"] = self.height_scene_report()
                runtime_reports["controller"] = self.height_controller_report()

        ReportedHeightEnv.__name__ = f"Reported{controller_type.__name__}"
        ReportedHeightEnv.__qualname__ = ReportedHeightEnv.__name__
        return ReportedHeightEnv

    source_rj45_env.configure_rj45_task = configure_height_case
    try:
        exit_code = baseline._run(args, source_root, task_path, task)
    finally:
        source_rj45_env.configure_rj45_task = original_configure
        source_rj45_env.evaluate_mating_stability_samples = original_stability
        try:
            sys.path.remove(str(source_src))
        except ValueError:
            pass
    if not configured_once:
        raise RuntimeError("frozen RJ45 configuration was not reached")
    if velocity_source == POSE_DIFFERENCE:
        runtime_reports["stability"] = stability_trace.report(runtime_reports.pop("stability_dt_s"))
    else:
        runtime_reports["stability"] = {"velocity_source": velocity_source}
    if set(runtime_reports) != {"scene", "controller", "overrides", "stability"}:
        raise RuntimeError("height runtime reports were not captured")
    scene_report = runtime_reports["scene"]
    table_provenance = verified_file_provenance(
        scene_report["table_source_path"],
        scene_report["table_source_sha256_before"],
        "table source",
    )
    scene_report["table_source_sha256_after"] = table_provenance["sha256_after"]
    scene_report["table_source_immutable"] = table_provenance["immutable"]
    runtime_reports["layout_config"] = verified_file_provenance(
        layout_path,
        layout_sha256_before,
        "layout config",
    )
    rewrite_height_report(
        args.output_dir / "report.json",
        case,
        args.layout_config,
        runtime_reports,
    )
    return exit_code


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    if not baseline._deadline_ok(args.deadline_utc):
        raise RuntimeError("deadline UTC has already passed")
    from .height_task import select_height_case

    if args.case_id is not None:
        case = select_height_case(
            args.layout_config,
            case_id=args.case_id,
            split=args.split,
        )
    else:
        case = select_height_case(
            args.layout_config,
            split=args.split,
            index=args.case_index,
        )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    task_path, task = baseline._load_nominal_contract(args.source_root, "nominal")
    source_root = args.source_root.expanduser().resolve(strict=True)
    from isaaclab.app import AppLauncher

    launcher_args: dict[str, Any] = {"headless": True, "device": args.device}
    if args.record_video:
        width, height = baseline.VIDEO_RESOLUTIONS[args.video_resolution]
        launcher_args.update({"enable_cameras": True, "width": width, "height": height})
        if args.video_presentation:
            launcher_args["rendering_mode"] = "quality"
    app = AppLauncher(launcher_args).app
    exit_code = 1
    try:
        exit_code = _run(args, source_root, task_path, task, case)
        return exit_code
    except BaseException as error:
        traceback.print_exc()
        artifact_type = ARTIFACT_TYPE if args.cable_mode == "physical" else NO_CABLE_ARTIFACT_TYPE
        baseline._write_json(
            args.output_dir / "failure.json",
            {
                "artifact_type": artifact_type,
                "status": "invalid",
                "error_type": type(error).__name__,
                "error": str(error),
                "height_case": case_report(case),
                "height_case_task_success": None,
                "training_executed": False,
            },
        )
        raise
    finally:
        try:
            import omni.kit.app

            omni.kit.app.get_app().post_quit(exit_code)
        finally:
            app.close(skip_cleanup=bool(args.record_video and exit_code == 0))


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["ARTIFACT_TYPE", "case_report", "main", "rewrite_height_report"]
