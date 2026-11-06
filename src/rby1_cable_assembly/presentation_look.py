"""Appearance of presentation videos; nothing here touches colliders, masses or joints.

The Seattle table asset is a black cabinet with a mount plate and a rail, and the
wide bench stretches both. A presentation shows a plain bench of the collider's
exact size instead, so what the viewer sees is what the cable and hands touch.
"""

from __future__ import annotations

from typing import Any, Sequence

LOOK_ROOT = "/World/BaselinePresentationLooks"
TOP_THICKNESS_M = 0.04
TOP_RGB = (0.80, 0.72, 0.60)
BODY_RGB = (0.56, 0.59, 0.63)
DOME_INTENSITY = 900.0
KEY_INTENSITY = 1800.0
KEY_ANGLE_DEG = 18.0
KEY_ROTATION_XYZ_DEG = (55.0, 0.0, 40.0)


def _material(stage: Any, name: str, rgb: Sequence[float], roughness: float) -> Any:
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, f"{LOOK_ROOT}/{name}")
    shader = UsdShade.Shader.Define(stage, f"{LOOK_ROOT}/{name}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _box(stage: Any, path: str, minimum: Sequence[float], maximum: Sequence[float], material: Any) -> None:
    from pxr import Gf, UsdGeom, UsdShade

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*((low + high) / 2.0 for low, high in zip(minimum, maximum))))
    cube.AddScaleOp().Set(Gf.Vec3f(*(high - low for low, high in zip(minimum, maximum))))
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)


def show_plain_bench(stage: Any, bench_path: str, bounds_min: Sequence[float], bounds_max: Sequence[float]) -> dict[str, Any]:
    """Replace the asset's look with a box of the collider's bounds; the collider stays."""

    from pxr import Usd, UsdGeom

    visuals = stage.GetPrimAtPath(f"{bench_path}/Visuals")
    if not visuals.IsValid():
        raise RuntimeError(f"bench has no visual hierarchy: {bench_path}")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        UsdGeom.Imageable(visuals).MakeInvisible()
    top_z = float(bounds_max[2])
    split = top_z - TOP_THICKNESS_M
    _box(stage, f"{LOOK_ROOT}/Bench/Body", bounds_min, (bounds_max[0], bounds_max[1], split),
         _material(stage, "BenchBody", BODY_RGB, 0.7))
    _box(stage, f"{LOOK_ROOT}/Bench/Top", (bounds_min[0], bounds_min[1], split), bounds_max,
         _material(stage, "BenchTop", TOP_RGB, 0.55))
    return {"hidden": str(visuals.GetPath()), "bounds_min": list(bounds_min), "bounds_max": list(bounds_max)}


def show_cable_tube(stage: Any, links_path: str) -> dict[str, Any]:
    """Swap each link's collider capsule for its overlapping visual capsule."""

    from pxr import Usd, UsdGeom

    links = stage.GetPrimAtPath(links_path)
    if not links.IsValid():
        raise RuntimeError(f"cable links are missing: {links_path}")
    swapped = 0
    # The cable is authored in the session layer, whose opinions outrank the edit target.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for link in links.GetChildren():
            UsdGeom.Imageable(stage.GetPrimAtPath(f"{link.GetPath()}/Collider")).MakeInvisible()
            UsdGeom.Imageable(stage.GetPrimAtPath(f"{link.GetPath()}/Visual")).MakeVisible()
            swapped += 1
    if swapped == 0:
        raise RuntimeError("cable has no links to show")
    return {"links": swapped}


def apply_studio_light(stage: Any) -> dict[str, Any]:
    """Brighten the scene's existing dome and key light and soften the key's shadow."""

    from pxr import Gf, Sdf, UsdGeom, UsdLux

    dome = UsdLux.DomeLight.Get(stage, "/World/Light")
    if dome:
        dome.CreateIntensityAttr().Set(DOME_INTENSITY)
        dome.CreateExposureAttr().Set(0.0)
    key = UsdLux.DistantLight.Get(stage, "/World/HeightKeyLight")
    if key:
        key.CreateIntensityAttr().Set(KEY_INTENSITY)
        key.CreateAngleAttr().Set(KEY_ANGLE_DEG)
        attribute = key.GetPrim().GetAttribute("xformOp:rotateXYZ")
        if attribute.IsValid():
            attribute.Set(Gf.Vec3f(*KEY_ROTATION_XYZ_DEG))
        else:
            UsdGeom.Xformable(key).AddRotateXYZOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Vec3f(*KEY_ROTATION_XYZ_DEG))
    return {"dome_found": bool(dome), "key_found": bool(key), "dome_intensity": DOME_INTENSITY,
            "key_intensity": KEY_INTENSITY}
