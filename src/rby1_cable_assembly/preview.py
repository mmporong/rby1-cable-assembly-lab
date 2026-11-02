"""Isaac Sim renderer for a scene preview, explicitly not a task rollout."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import traceback

from .assets import file_sha256, usd_subtree_counts, validate_runtime_source_counts
from .scene import build_scene, load_scene_config


def _deadline(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("deadline UTC must be ISO-8601") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("deadline UTC must include a timezone")
    return parsed.astimezone(timezone.utc)


def _deadline_ok(value: datetime | None) -> bool:
    return value is None or datetime.now(timezone.utc) <= value


def _arguments() -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-config", type=Path, default=repo / "configs/scene.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--deadline-utc", type=_deadline)
    return parser.parse_args()


def validate_bench_placement(placement: dict) -> None:
    minimum, maximum = placement["collision_world_min_m"], placement["collision_world_max_m"]
    values = [*minimum, *maximum, placement["ground_top_m"], placement["fixture_base_z_m"]]
    if not all(math.isfinite(float(value)) for value in values):
        raise RuntimeError("bench world bounds are not finite")
    tolerance = placement["tolerance_m"]
    if minimum[2] >= maximum[2] or abs(minimum[2] - placement["ground_top_m"]) > tolerance:
        raise RuntimeError("bench collider does not meet the floor within placement tolerance")
    gap = placement["fixture_base_z_m"] - maximum[2]
    if gap < -1e-4 or gap > tolerance:
        raise RuntimeError("fixture base is below or too far above the bench collider top")


def _render(args: argparse.Namespace) -> int:
    import omni.replicator.core as rep
    import omni.usd
    import omni.kit.app
    from pxr import Gf, Usd, UsdGeom
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaacsim.core.utils.stage import is_stage_loading
    import numpy as np
    from PIL import Image

    if not _deadline_ok(args.deadline_utc):
        raise RuntimeError("deadline UTC has already passed")
    rep.orchestrator.set_capture_on_play(False)
    artifacts = build_scene(source_root=args.source_root, output_dir=args.output_dir,
                            scene_config=args.scene_config)
    print("preview: scene authored", flush=True)
    context = omni.usd.get_context()
    if not context.open_stage(str(artifacts.scene_usd)):
        raise RuntimeError("Isaac Sim could not open the authored scene")
    updates = 0
    while is_stage_loading() and updates < 600:
        if not _deadline_ok(args.deadline_utc):
            raise RuntimeError("deadline UTC passed while loading runtime assets")
        omni.kit.app.get_app().update()
        updates += 1
    if is_stage_loading():
        raise RuntimeError("runtime assets did not finish loading within 600 app updates")
    material_warmup_updates = 50
    for _ in range(material_warmup_updates):
        if not _deadline_ok(args.deadline_utc):
            raise RuntimeError("deadline UTC passed during material warm-up")
        omni.kit.app.get_app().update()
    stage = context.get_stage()
    resolved_counts = {"robot": usd_subtree_counts(stage, "/World/Robot"),
                       "seattle_table": usd_subtree_counts(stage, "/World/SimReadySeattleTable")}
    validate_runtime_source_counts(resolved_counts)
    config = load_scene_config(args.scene_config)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy])
    bench_box = bounds.ComputeWorldBound(stage.GetPrimAtPath("/World/SimReadySeattleTable/Collisions")).ComputeAlignedBox()
    bench_placement = {"collision_world_min_m": list(bench_box.GetMin()),
                       "collision_world_max_m": list(bench_box.GetMax()),
                       "ground_top_m": 0.02,
                       "fixture_base_z_m": config["simready"]["fixture_base_z_m"],
                       "tolerance_m": 0.02}
    validate_bench_placement(bench_placement)
    print("preview: runtime assets resolved " + json.dumps(resolved_counts), flush=True)
    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0, device=args.device,
                                         physics_prim_path="/World/PhysicsScene"))
    sim.reset()
    for _ in range(12):
        if not _deadline_ok(args.deadline_utc):
            raise RuntimeError("deadline UTC passed during render warm-up")
        sim.step(render=True)
    sim.pause()
    print("preview: physics warmup complete; timeline paused", flush=True)

    image_records = []
    for camera_config in config["render"]["cameras"]:
        camera_path = f"/World/PreviewCameras/{camera_config['name']}"
        camera = UsdGeom.Camera.Define(stage, camera_path)
        camera.CreateFocalLengthAttr(30.0)
        camera.CreateHorizontalApertureAttr(36.0)
        eye = Gf.Vec3d(*camera_config["eye_world_m"])
        lookat = Gf.Vec3d(*camera_config["lookat_world_m"])
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, lookat, Gf.Vec3d(0, 0, 1)).GetInverse())
        render_product = rep.create.render_product(camera_path, tuple(config["render"]["resolution"]))
        annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        annotator.attach([render_product])
        print(f"preview: capture {camera_config['name']} starting", flush=True)
        target = args.output_dir / f"{camera_config['name']}.png"
        try:
            for _ in range(48):
                if not _deadline_ok(args.deadline_utc):
                    raise RuntimeError("deadline UTC passed during camera rendering")
                sim.render()
            rgb = np.asarray(annotator.get_data())
            width, height = config["render"]["resolution"]
            if rgb.dtype != np.uint8 or rgb.shape not in {(height, width, 3), (height, width, 4)}:
                raise RuntimeError(f"invalid RGB annotator buffer: {rgb.shape}, {rgb.dtype}")
            if float(rgb[:, :, :3].std()) < 1.0:
                raise RuntimeError("RGB annotator returned an empty or nearly uniform frame")
            Image.fromarray(rgb[:, :, :3]).save(target)
        finally:
            try:
                annotator.detach()
            finally:
                render_product.destroy()
        print(f"preview: capture {camera_config['name']} saved", flush=True)
        image_records.append({"name": camera_config["name"], "path": str(target),
                              "sha256": file_sha256(target), "camera": camera_config})

    report_path = args.output_dir / "scene-report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report.update({"physics_simulated": True, "physics_warmup_steps": 12,
                   "full_task_success": None, "task_control_executed": False,
                   "renders": image_records,
                   "renderer": {"resolution": config["render"]["resolution"],
                                "mode": "RTX via Isaac Sim Replicator",
                                "asset_loading_updates": updates,
                                "material_warmup_updates": material_warmup_updates,
                                "capture_method": "CPU RGB annotator after render-only updates",
                                "render_only_updates_per_camera": 48,
                                "capture_physics_steps": 0,
                                "capture_on_play": False,
                                "shutdown_mode": "SimulationApp.close(skip_cleanup=True) after successful capture",
                                "bench_placement": bench_placement,
                                "resolved_source_counts": resolved_counts}})
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    args = _arguments()
    if not _deadline_ok(args.deadline_utc):
        raise RuntimeError("deadline UTC has already passed")
    if args.output_dir.exists():
        raise FileExistsError(f"output directory already exists: {args.output_dir}")
    from isaaclab.app import AppLauncher
    launcher = AppLauncher({"headless": args.headless, "device": args.device,
                            "width": 1920, "height": 1080, "enable_cameras": True})
    app = launcher.app
    exit_code = 1
    try:
        exit_code = _render(args)
        return exit_code
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        try:
            import omni.kit.app
            omni.kit.app.get_app().post_quit(exit_code)
        finally:
            app.close(skip_cleanup=exit_code == 0)


if __name__ == "__main__":
    sys.exit(main())
