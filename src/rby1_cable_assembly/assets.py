"""Resolve and verify immutable scene-preview inputs without vendoring them."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


EXPECTED_FILES = {
    "robot": ("assets/generated/tasks/rj45-v1/robot.usda", "797282bdb19982fdf629cc87478d2a4edee218b8744d82d75aca326979ea222c"),
    "plug": ("assets/generated/tasks/rj45-v1/plug.usda", "a5de73a569df4da2a87436e214bdcc07208dddb42b0bfbc67787d514aa3529a9"),
    "socket": ("assets/generated/tasks/rj45-v1/socket.usda", "d0f436ca28bbe2091377681e44320558061fd60311fa0f5f6dbac7fba8197c64"),
    "rby1_model": ("assets/cache/rby1/model_v_1_2_m.usd", "d72d5e97fded5d4e6e5f59d0248753d3ba7814d00b6bf7eeee9652ac265f069a"),
}
EXPECTED_SIMREADY = {
    "isaac_seattle_lab_table": {
        "physical_role": "physical_interaction_static",
        "verified_url": "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Props/Mounts/SeattleLabTable/table_instanceable.usd",
        "verified_sha256": "479ed8fd374d8eafdedf3ca3b9d0d5981ffc6d5c5016929347f748be93d5df17",
    },
    "isaac_simple_room": {
        "physical_role": "visual_background",
        "verified_url": "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Environments/Simple_Room/simple_room.usd",
        "verified_sha256": "6a1f66ad8ff255db16b35de7a5a5b5c40f3acb257b8504ab23562fe95660db4d",
    },
}


@dataclass(frozen=True)
class SceneAssets:
    source_root: Path
    robot: Path
    plug: Path
    socket: Path
    rby1_model: Path
    hashes: dict[str, str]
    simready: dict[str, dict[str, Any]]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_assets(source_root: str | Path) -> SceneAssets:
    root = Path(source_root).expanduser().resolve(strict=True)
    resolved: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    for name, (relative, expected) in EXPECTED_FILES.items():
        path = (root / relative).resolve(strict=True)
        if root not in path.parents:
            raise ValueError(f"asset escapes source root: {relative}")
        actual = file_sha256(path)
        if actual != expected:
            raise ValueError(f"source hash mismatch for {relative}: {actual}")
        resolved[name], hashes[relative] = path, actual

    manifest_path = root / "configs/assets.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    wanted = set(EXPECTED_SIMREADY)
    simready = {item["id"]: item for item in manifest["assets"] if item.get("id") in wanted}
    if set(simready) != wanted:
        raise ValueError("canonical manifest lacks required SimReady references")
    for item in simready.values():
        if item.get("kind") != "external_runtime" or not str(item.get("verified_url", "")).startswith("https://"):
            raise ValueError(f"unverified external runtime asset: {item.get('id')}")
        expected = EXPECTED_SIMREADY[item["id"]]
        if any(item.get(key) != value for key, value in expected.items()):
            raise ValueError(f"external runtime provenance changed: {item['id']}")
    return SceneAssets(root, resolved["robot"], resolved["plug"], resolved["socket"],
                       resolved["rby1_model"], hashes, simready)


def source_snapshot(assets: SceneAssets) -> dict[str, str]:
    """Re-hash inputs so callers can prove that scene authoring did not mutate them."""
    return {relative: file_sha256(assets.source_root / relative) for relative in assets.hashes}


def usd_subtree_counts(stage: Any, prim_path: str) -> dict[str, int]:
    """Count resolved geometry, materials, and enabled colliders under a USD prim."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    root = stage.GetPrimAtPath(prim_path)
    prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))[1:] if root.IsValid() else []
    active_colliders = 0
    for prim in prims:
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            if enabled is not False:
                active_colliders += 1
    return {
        "descendants": len(prims),
        "meshes": sum(1 for prim in prims if prim.IsA(UsdGeom.Mesh)),
        "materials": sum(1 for prim in prims if prim.IsA(UsdShade.Material)),
        "active_colliders": active_colliders,
    }


def validate_runtime_source_counts(counts: Mapping[str, Mapping[str, int]]) -> None:
    """Reject visually or physically incomplete runtime source composition."""
    robot = counts.get("robot", {})
    table = counts.get("seattle_table", {})
    if robot.get("meshes", 0) <= 0:
        raise RuntimeError("official RB-Y1 source resolved no mesh geometry")
    if table.get("meshes", 0) <= 0 or table.get("active_colliders", 0) <= 0:
        raise RuntimeError("SimReady Seattle table dependencies lack resolved mesh or active collision geometry")
