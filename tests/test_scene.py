from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from rby1_cable_assembly.assets import (
    EXPECTED_FILES,
    resolve_assets,
    source_snapshot,
    usd_subtree_counts,
    validate_runtime_source_counts,
)
from rby1_cable_assembly.preview import validate_bench_placement
from rby1_cable_assembly.scene import build_scene, load_scene_config, select_case


REPO = Path(__file__).resolve().parents[1]
SOURCE = Path(
    os.environ.get(
        "RBY1_FROZEN_SOURCE_ROOT",
        "/opt/homedata/rby1-storage/immutable-inputs/rj45-evidence-104721a",
    )
)
SCENE_CONFIG = REPO / "configs/scene.json"


def test_canonical_inputs_are_hash_verified_and_external_assets_have_roles():
    assets = resolve_assets(SOURCE)
    assert len(assets.hashes) == len(EXPECTED_FILES) == 4
    assert assets.simready["isaac_seattle_lab_table"]["physical_role"] == "physical_interaction_static"
    assert assets.simready["isaac_simple_room"]["physical_role"] == "visual_background"
    assert all(item["kind"] == "external_runtime" for item in assets.simready.values())


def test_selected_case_comes_from_27_case_layout_manifest():
    case = select_case(load_scene_config(SCENE_CONFIG), REPO)
    assert case["case_id"].startswith("height-")
    assert case["status"] == "proposal_requires_ik_collision_and_physics_admission"


def test_scene_composes_supports_sources_and_24_link_cable_without_mutating_inputs(tmp_path):
    assets = resolve_assets(SOURCE)
    before = source_snapshot(assets)
    output = tmp_path / "preview"
    artifacts = build_scene(source_root=SOURCE, output_dir=output, scene_config=SCENE_CONFIG)
    assert source_snapshot(assets) == before
    report = json.loads((output / "scene-report.json").read_text())
    assert report["artifact_type"] == "scene_preview_not_task_rollout"
    assert report["full_task_success"] is None
    assert report["physics_simulated"] is False
    assert report["source_immutable"] is True
    assert report["physical_cable"]["link_count"] == 24

    stage = Usd.Stage.Open(str(artifacts.scene_usd), load=Usd.Stage.LoadNone)
    assert stage and stage.GetPrimAtPath("/World/Robot").IsValid()
    assert UsdPhysics.FixedJoint.Get(stage, "/World/Robot/joints/assembly_fixed_base")
    assert stage.GetPrimAtPath("/World/Plug").IsValid()
    assert stage.GetPrimAtPath("/World/Socket").IsValid()
    links = [prim for prim in stage.Traverse() if str(prim.GetPath()).startswith("/World/Cable/Links/link_")
             and prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    joints = [prim for prim in stage.Traverse() if str(prim.GetPath()).startswith("/World/Cable/Joints/")
              and prim.IsA(UsdPhysics.SphericalJoint)]
    assert len(links) == len(joints) == 24
    first_joint = UsdPhysics.SphericalJoint.Get(stage, "/World/Cable/Joints/plug_to_00")
    plug_matrix = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Plug")).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )
    link_matrix = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Cable/Links/link_00")).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )
    plug_anchor = plug_matrix.Transform(Gf.Vec3d(*first_joint.GetLocalPos0Attr().Get()))
    link_anchor = link_matrix.Transform(Gf.Vec3d(*first_joint.GetLocalPos1Attr().Get()))
    assert Gf.GetLength(plug_anchor - link_anchor) < 1.0e-7
    orange = UsdShade.Material.Get(stage, "/World/Cable/OrangeRenderMaterial")
    assert orange and orange.GetSurfaceOutput().HasConnectedSource()
    hidden = report["render_geometry"]["hidden_collision_only_paths"]
    assert "/World/Plug/Collision/nose" in hidden
    assert "/World/Socket/Collision/backstop" in hidden
    assert "/World/Robot/link_left_arm_5/collisions/mesh_0/capsule" in hidden
    for path in hidden:
        assert UsdGeom.Imageable(stage.GetPrimAtPath(path)).GetVisibilityAttr().Get() == "invisible"
    # Gripper meshes intentionally carry collision APIs but are also the original visuals.
    visual_gripper = stage.GetPrimAtPath(
        "/World/Robot/left_gripper/ee_left/visuals/EE_BODY/Scene/mesh"
    )
    assert visual_gripper.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdGeom.Imageable(visual_gripper).GetVisibilityAttr().Get() != "invisible"

    tops = [stage.GetPrimAtPath(f"/World/Fixtures/{name}").GetCustomDataByKey("preview:support_top_world_m")
            for name in ("Plug", "Adapter", "Assembly")]
    assert tops[0][1] == pytest.approx(-0.24)
    assert tops[1][1] == pytest.approx(0.24)
    assert tops[2][1] == pytest.approx(0.0)
    assert abs(tops[0][1] - tops[1][1]) == pytest.approx(0.48)


def test_scene_output_must_be_fresh(tmp_path):
    output = tmp_path / "preview"
    build_scene(source_root=SOURCE, output_dir=output, scene_config=SCENE_CONFIG)
    with pytest.raises(FileExistsError):
        build_scene(source_root=SOURCE, output_dir=output, scene_config=SCENE_CONFIG)


def test_preview_help_does_not_import_isaac_runtime():
    result = subprocess.run([sys.executable, "-m", "rby1_cable_assembly.preview", "--help"],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "--source-root" in result.stdout and "--deadline-utc" in result.stdout


def test_bench_world_placement_rejects_floating_or_buried_fixtures():
    placement = {"collision_world_min_m": [0.3, -0.3, 0.0288],
                 "collision_world_max_m": [1.2, 0.3, 0.4288],
                 "ground_top_m": 0.02, "fixture_base_z_m": 0.43, "tolerance_m": 0.02}
    validate_bench_placement(placement)
    with pytest.raises(RuntimeError, match="floor"):
        validate_bench_placement({**placement, "collision_world_min_m": [0.3, -0.3, 0.4]})
    with pytest.raises(RuntimeError, match="fixture"):
        validate_bench_placement({**placement, "fixture_base_z_m": 0.3})


def _reference_stage(stage_path: Path, referenced_path: Path, *, local_scopes: bool = False) -> None:
    stage = Usd.Stage.CreateNew(str(stage_path))
    root = UsdGeom.Xform.Define(stage, "/Table").GetPrim()
    stage.SetDefaultPrim(root)
    root.GetReferences().AddReference(Sdf.Reference(str(referenced_path)))
    if local_scopes:
        stage.DefinePrim("/Table/Visuals", "Scope")
        stage.DefinePrim("/Table/Collisions", "Scope")
    stage.GetRootLayer().Save()


def test_runtime_source_gate_rejects_top_layer_with_unresolved_table_dependency(tmp_path):
    top = tmp_path / "table_instanceable.usda"
    _reference_stage(top, tmp_path / "missing-table.usda", local_scopes=True)
    stage = Usd.Stage.Open(str(top))
    table = usd_subtree_counts(stage, "/Table")
    assert table == {"descendants": 2, "meshes": 0, "materials": 0, "active_colliders": 0}
    counts = {"robot": {"meshes": 1}, "seattle_table": table}
    with pytest.raises(RuntimeError, match="dependencies"):
        validate_runtime_source_counts(counts)


def test_runtime_source_gate_accepts_resolved_table_mesh_and_collider(tmp_path):
    geometry = tmp_path / "table.usda"
    geometry_stage = Usd.Stage.CreateNew(str(geometry))
    root = UsdGeom.Xform.Define(geometry_stage, "/Table").GetPrim()
    geometry_stage.SetDefaultPrim(root)
    mesh = UsdGeom.Mesh.Define(geometry_stage, "/Table/TopMesh")
    mesh.CreatePointsAttr([(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (0.0, 1.0, 0.0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    geometry_stage.GetRootLayer().Save()

    top = tmp_path / "table_instanceable.usda"
    _reference_stage(top, geometry)
    stage = Usd.Stage.Open(str(top))
    table = usd_subtree_counts(stage, "/Table")
    assert table["meshes"] == 1
    assert table["active_colliders"] == 1
    validate_runtime_source_counts({"robot": {"meshes": 1}, "seattle_table": table})
