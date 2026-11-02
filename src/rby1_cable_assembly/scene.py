"""USD composition for the non-rollout RB-Y1 cable-assembly preview."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from .assets import SceneAssets, resolve_assets, source_snapshot
from .layouts import generate_manifest, load_config
from .physical_cable import PhysicalCableConfig, author_physical_cable


@dataclass(frozen=True)
class SceneArtifacts:
    scene_usd: Path
    cable_overlay_usd: Path
    case: dict[str, Any]
    report: dict[str, Any]


def load_scene_config(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"schema_version", "task_config", "case", "render", "appearance", "simready"}
    if not isinstance(data, dict) or set(data) != required or data["schema_version"] != 1:
        raise ValueError("unsupported scene configuration")
    if set(data["case"]) != {"split", "index"} or data["case"]["split"] not in {"train", "dev", "eval"}:
        raise ValueError("scene case must select a manifest split and index")
    if type(data["case"]["index"]) is not int or data["case"]["index"] < 0:
        raise ValueError("scene case index must be a non-negative integer")
    render = data["render"]
    if render.get("resolution") != [1920, 1080] or len(render.get("cameras", [])) != 2:
        raise ValueError("scene preview requires two 1920x1080 cameras")
    return data


def select_case(config: Mapping[str, Any], repo_root: Path) -> dict[str, Any]:
    task_path = (repo_root / config["task_config"]).resolve(strict=True)
    manifest = generate_manifest(load_config(task_path))
    split, index = config["case"]["split"], config["case"]["index"]
    try:
        return manifest["splits"][split][index]
    except IndexError as error:
        raise ValueError("scene case index is outside the selected split") from error


def _cube(stage: Any, path: str, center: tuple[float, float, float], scale: tuple[float, float, float], color: tuple[float, float, float], collision: bool = True) -> None:
    from pxr import Gf, UsdGeom, UsdPhysics
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*scale))
    cube.CreateDisplayColorAttr().Set([Gf.Vec3f(*color)])
    if collision:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)


def _reference(stage: Any, path: str, asset: str, position: tuple[float, float, float]) -> Any:
    from pxr import Gf, Sdf, UsdGeom
    xform = UsdGeom.Xform.Define(stage, path)
    xform.GetPrim().GetReferences().AddReference(Sdf.Reference(asset))
    translate = xform.GetPrim().GetAttribute("xformOp:translate")
    if translate.IsValid():
        value = Gf.Vec3f(*position) if str(translate.GetTypeName()) == "float3" else Gf.Vec3d(*position)
        translate.Set(value)
    else:
        xform.AddTranslateOp().Set(Gf.Vec3d(*position))
    return xform.GetPrim()


def _hide_collision_only_geometry(stage: Any, roots: tuple[str, ...]) -> list[str]:
    """Hide collision-only proxy branches while retaining collidable visual meshes."""
    from pxr import Usd, UsdGeom, UsdPhysics

    hidden: list[str] = []
    for root_path in roots:
        root = stage.GetPrimAtPath(root_path)
        for prim in list(Usd.PrimRange(root))[1:]:
            components = {part.lower() for part in str(prim.GetPath()).split("/")}
            if (prim.HasAPI(UsdPhysics.CollisionAPI)
                    and components.intersection({"collision", "collisions"})
                    and prim.IsA(UsdGeom.Imageable)):
                UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                hidden.append(str(prim.GetPath()))
    return hidden


def build_scene(*, source_root: str | Path, output_dir: str | Path,
                scene_config: str | Path, repo_root: str | Path | None = None) -> SceneArtifacts:
    """Build a preview composition. This function does not run or claim task success."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    config_path = Path(scene_config).resolve(strict=True)
    root = Path(repo_root).resolve() if repo_root else config_path.parents[1]
    config = load_scene_config(config_path)
    assets: SceneAssets = resolve_assets(source_root)
    before = source_snapshot(assets)
    case = select_case(config, root)
    layout = case["layout"]

    scene_path, cable_path = output / "scene-preview.usda", output / "scene-preview-cable.usda"
    stage = Usd.Stage.CreateNew(str(scene_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    world.SetCustomDataByKey("preview:artifact_type", "scene_preview_not_task_rollout")
    world.SetCustomDataByKey("preview:full_task_success_status", "not_evaluated")
    world.SetCustomDataByKey("preview:physics_simulated", False)
    world.SetCustomDataByKey("preview:base_mode", "fixed")
    world.SetCustomDataByKey("preview:case_id", case["case_id"])

    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    physics.CreateGravityMagnitudeAttr(9.81)
    _reference(stage, "/World/Robot", str(assets.robot), (0.0, 0.0, 0.0))

    simready = config["simready"]
    table_record = assets.simready["isaac_seattle_lab_table"]
    if simready.get("seattle_table", True):
        table = _reference(stage, "/World/SimReadySeattleTable", table_record["verified_url"], tuple(simready["table_position_m"]))
        scale = table.GetAttribute("xformOp:scale")
        if not scale.IsValid():
            scale = UsdGeom.Xformable(table).AddScaleOp(UsdGeom.XformOp.PrecisionDouble).GetAttr()
        scale.Set(Gf.Vec3d(*simready["table_scale_xyz"]))
        table.SetCustomDataByKey("preview:physical_role", table_record["physical_role"])
    room_record = assets.simready["isaac_simple_room"]
    if simready.get("simple_room", False):
        room = _reference(stage, "/World/VisualBackground", room_record["verified_url"], tuple(simready["room_position_m"]))
        room.SetCustomDataByKey("preview:physical_role", "visual_background_only")

    graphite = tuple(config["appearance"]["graphite_rgb"])
    blue = tuple(config["appearance"]["blue_rgb"])
    floor = 0.02
    _cube(stage, "/World/Ground", (0.45, 0.0, floor / 2), (4.0, 3.0, floor), (0.12, 0.13, 0.15))
    supports = (
        ("Plug", layout["plug_support_top_world_m"], graphite),
        ("Adapter", layout["adapter_support_top_world_m"], blue),
        ("Assembly", layout["assembly_frame_origin_world_m"], graphite),
    )
    for name, top, color in supports:
        x, y, z = (float(value) for value in top)
        width, depth, slab = 0.19, 0.17, 0.035
        base_z = float(simready["fixture_base_z_m"])
        height = z - slab - base_z
        if height <= 0:
            raise ValueError("support top is too low for the configured bench and slab")
        _cube(stage, f"/World/Fixtures/{name}/Column", (x, y, base_z + height / 2), (0.09, 0.09, height), color)
        _cube(stage, f"/World/Fixtures/{name}/Top", (x, y, z - slab / 2), (width, depth, slab), color)
        stage.GetPrimAtPath(f"/World/Fixtures/{name}").SetCustomDataByKey(
            "preview:support_top_world_m", Gf.Vec3d(x, y, z)
        )

    plug_top = tuple(float(v) for v in layout["plug_support_top_world_m"])
    adapter_top = tuple(float(v) for v in layout["adapter_support_top_world_m"])
    plug_position = (plug_top[0], plug_top[1], plug_top[2] + 0.012)
    socket_position = (adapter_top[0], adapter_top[1], adapter_top[2] + 0.018)
    _reference(stage, "/World/Plug", str(assets.plug), plug_position)
    _reference(stage, "/World/Socket", str(assets.socket), socket_position)
    hidden_collision_paths = _hide_collision_only_geometry(
        stage, ("/World/Robot", "/World/Plug", "/World/Socket")
    )

    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/SoftDome")
    dome.CreateIntensityAttr(float(config["appearance"]["dome_intensity"]))
    dome.CreateExposureAttr(float(config["appearance"]["exposure"]))
    key = UsdLux.DistantLight.Define(stage, "/World/Lights/Key")
    key.CreateIntensityAttr(float(config["appearance"]["key_intensity"]))
    key.CreateAngleAttr(4.0)
    stage.GetRootLayer().Save()

    plug_local_anchor = Gf.Vec3d(0.0, -0.01637, 0.0005)
    plug_matrix = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Plug")).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )
    cable_anchor = plug_matrix.Transform(plug_local_anchor)
    cable_exit = plug_matrix.TransformDir(Gf.Vec3d(0.0, -1.0, 0.0)).GetNormalized()
    cable_config = PhysicalCableConfig(prim_path="/World/Cable", plug_prim_path="/World/Plug",
                                       table_top_z_m=plug_top[2])
    cable = author_physical_cable(stage, "/World/Plug", tuple(cable_anchor),
                                  tuple(cable_exit), cable_config,
                                  plug_local_anchor=tuple(plug_local_anchor))
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        cable_material = UsdShade.Material.Define(stage, "/World/Cable/OrangeRenderMaterial")
        surface = UsdShade.Shader.Define(stage, "/World/Cable/OrangeRenderMaterial/PreviewSurface")
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*config["appearance"]["cable_orange_rgb"])
        )
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.46)
        surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        cable_material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        for link in cable.link_paths:
            collider = stage.GetPrimAtPath(f"{link}/Collider")
            UsdGeom.Gprim(collider).CreateDisplayColorAttr().Set(
                [Gf.Vec3f(*config["appearance"]["cable_orange_rgb"])]
            )
            UsdShade.MaterialBindingAPI.Apply(collider).Bind(cable_material)
    stage.GetSessionLayer().Export(str(cable_path))
    stage.GetRootLayer().subLayerPaths.append(cable_path.name)
    stage.GetRootLayer().Save()

    after = source_snapshot(assets)
    report = {
        "schema_version": 1,
        "artifact_type": "scene_preview_not_task_rollout",
        "full_task_success": None,
        "physics_simulated": False,
        "physics_topology_authored": True,
        "task_control_executed": False,
        "case": case,
        "base_mode": "fixed",
        "scene_usd": str(scene_path),
        "cable_overlay_usd": str(cable_path),
        "physical_cable": cable.describe(),
        "cable_initial_anchor_world_m": list(cable_anchor),
        "source_hashes_before": before,
        "source_hashes_after": after,
        "source_immutable": before == after,
        "external_runtime_assets": assets.simready,
        "simready_placement": simready,
        "appearance": config["appearance"],
        "render_geometry": {"source_visuals_preserved": True,
                            "collision_proxies_visible": False,
                            "hidden_collision_only_paths": hidden_collision_paths,
                            "cable_material": "orange UsdPreviewSurface roughness 0.46"},
        "limitations": ["scene composition only", "no controller rollout", "no insertion-success measurement",
                        "scaled SimReady bench and fixture dimensions are simulation design assumptions"],
    }
    (output / "scene-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return SceneArtifacts(scene_path, cable_path, case, report)
