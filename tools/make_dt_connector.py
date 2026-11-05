#!/usr/bin/env python3
"""Generate the simplified automotive sealed connector used by the task.

The envelope follows public Deutsch DT 4-way part dimensions (about 48 x 21 x 20 mm).
It is a test connector in that form, not a vendor model: contacts, seal, and the
locking latch are absent, and the mating clearance is a simulation design value.
"""

from __future__ import annotations

import json
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

WIDTH_M = 0.0208
HEIGHT_M = 0.0197
PLUG_REAR_LENGTH_M = 0.026
PLUG_NOSE_LENGTH_M = 0.022
NOSE_WIDTH_M = 0.0170
NOSE_HEIGHT_M = 0.0160
SIDE_CLEARANCE_M = 0.0003
SOCKET_LENGTH_M = 0.050
CAVITY_DEPTH_M = 0.020
PLUG_MASS_KG = 0.015
SOCKET_MASS_KG = 0.040
STATIC_FRICTION = 0.8
DYNAMIC_FRICTION = 0.6
CONTACT_OFFSET_M = 2.0e-5
BODY_RGB = (0.13, 0.13, 0.14)
NOSE_RGB = (0.20, 0.21, 0.23)
WEDGE_RGB = (0.86, 0.46, 0.10)


def _box(stage, path: str, minimum, maximum, color=None):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    size = [high - low for low, high in zip(minimum, maximum)]
    center = [(low + high) / 2 for low, high in zip(minimum, maximum)]
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    if color is not None:
        cube.CreateDisplayColorAttr().Set([Gf.Vec3f(*color)])
    return cube


def _collider(stage, root: str, name: str, minimum, maximum, material):
    prim = _box(stage, f"{root}/Collision/{name}", minimum, maximum).GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    prim.AddAppliedSchema("PhysxCollisionAPI")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(CONTACT_OFFSET_M)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def _stage(path: Path, root_name: str, mass: float):
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{root_name}").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(mass)
    root.SetCustomDataByKey("connector:model", "simplified_sealed_automotive_form_no_contacts_no_latch")
    material = UsdShade.Material.Define(stage, f"/{root_name}/ContactMaterial")
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(STATIC_FRICTION)
    api.CreateDynamicFrictionAttr(DYNAMIC_FRICTION)
    api.CreateRestitutionAttr(0.0)
    return stage, material


def build_plug(path: Path) -> dict:
    half_w, half_h = WIDTH_M / 2, HEIGHT_M / 2
    nose_w, nose_h = NOSE_WIDTH_M / 2, NOSE_HEIGHT_M / 2
    rear_min_y = -(PLUG_REAR_LENGTH_M + PLUG_NOSE_LENGTH_M) / 2
    shoulder_y = rear_min_y + PLUG_REAR_LENGTH_M
    tip_y = shoulder_y + PLUG_NOSE_LENGTH_M
    stage, material = _stage(path, "Plug", PLUG_MASS_KG)
    rear = ((-half_w, rear_min_y, -half_h), (half_w, shoulder_y, half_h))
    nose = ((-nose_w, shoulder_y, -nose_h), (nose_w, tip_y, nose_h))
    _box(stage, "/Plug/Visual/rear", *rear, BODY_RGB)
    _box(stage, "/Plug/Visual/nose", *nose, NOSE_RGB)
    _box(stage, "/Plug/Visual/wedge", (-half_w, shoulder_y - 0.008, -half_h - 0.0002),
         (half_w, shoulder_y - 0.004, half_h + 0.0002), WEDGE_RGB)
    _collider(stage, "/Plug", "rear", *rear, material)
    _collider(stage, "/Plug", "nose", *nose, material)
    stage.GetRootLayer().Save()
    return {"rear_min_y_m": rear_min_y, "shoulder_y_m": shoulder_y, "tip_y_m": tip_y}


def build_socket(path: Path) -> dict:
    half_w, half_h = WIDTH_M / 2, HEIGHT_M / 2
    cavity_w = NOSE_WIDTH_M / 2 + SIDE_CLEARANCE_M
    cavity_h = NOSE_HEIGHT_M / 2 + SIDE_CLEARANCE_M
    front_y = -SOCKET_LENGTH_M / 2
    back_y = front_y + CAVITY_DEPTH_M
    rear_y = SOCKET_LENGTH_M / 2
    stage, material = _stage(path, "Socket", SOCKET_MASS_KG)
    parts = {
        "wall_left": ((-half_w, front_y, -half_h), (-cavity_w, back_y, half_h)),
        "wall_right": ((cavity_w, front_y, -half_h), (half_w, back_y, half_h)),
        "wall_bottom": ((-cavity_w, front_y, -half_h), (cavity_w, back_y, -cavity_h)),
        "wall_top": ((-cavity_w, front_y, cavity_h), (cavity_w, back_y, half_h)),
        "body": ((-half_w, back_y, -half_h), (half_w, rear_y, half_h)),
    }
    for name, (low, high) in parts.items():
        _box(stage, f"/Socket/Visual/{name}", low, high, BODY_RGB)
        _collider(stage, "/Socket", name, low, high, material)
    stage.GetRootLayer().Save()
    return {"front_y_m": front_y, "back_y_m": back_y}


def main() -> None:
    plug = build_plug(CONFIGS / "connector_dt_plug.usda")
    socket = build_socket(CONFIGS / "connector_dt_socket.usda")
    print(json.dumps({"plug": plug, "socket": socket}, indent=1))


if __name__ == "__main__":
    main()
