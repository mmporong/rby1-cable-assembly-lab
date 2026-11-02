from copy import deepcopy
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from rby1_cable_assembly.height_task import (
    apply_case_overrides, derive_case_overrides, select_height_case, validate_allowlisted_diff,
)
from rby1_cable_assembly.height_scene import prepare_runtime_bench, staged_cable_boundaries
from rby1_cable_assembly.physical_cable import PhysicalCableConfig
import numpy as np


REPO = Path(__file__).parents[1]
SOURCE = Path("/opt/homedata/rby1-storage/immutable-inputs/rj45-evidence-104721a")


def frozen_task():
    return json.loads((SOURCE / "configs/tasks/rj45-v1.json").read_text())


def test_case_roots_use_collider_underside_and_keep_evaluation_protected():
    case = select_height_case(REPO / "configs/task.json", case_id="height-ead66448086f5320")
    task = frozen_task()
    before = deepcopy(task)
    overrides = derive_case_overrides(case, task)
    assert overrides["plug_initial_position_m"][2] == pytest.approx(0.683075)
    assert overrides["socket_initial_position_m"][2] == pytest.approx(0.731)
    assert len(overrides["height_coupled_ik"]["preferred_joint_positions_rad"]) == 20
    cfg = SimpleNamespace(rj45_task=task, plug=SimpleNamespace(init_state=SimpleNamespace()),
                          socket=SimpleNamespace(init_state=SimpleNamespace()))
    assert apply_case_overrides(cfg, task, overrides) is task
    assert task["evaluation"] == before["evaluation"]
    assert task["contact"] == before["contact"]
    assert task["plug"]["initial_orientation_wxyz"] == before["plug"]["initial_orientation_wxyz"]
    assert cfg.assembly_socket_goal_m == (0.4, 0.0, 0.9)
    validate_allowlisted_diff(before, task)
    task["evaluation"]["max_contact_force_n"] = 100
    with pytest.raises(ValueError, match="protected"):
        validate_allowlisted_diff(before, task)


def test_case_selection_does_not_move_a_case_across_splits():
    case = select_height_case(REPO / "configs/task.json", index=0)
    with pytest.raises(ValueError, match="selected split"):
        select_height_case(REPO / "configs/task.json", case_id=case.case_id, split="eval")
    with pytest.raises(ValueError, match="outside"):
        select_height_case(REPO / "configs/task.json", index=-1)


def test_runtime_nest_reference_keeps_cube_geometry_and_clearance(tmp_path):
    source = frozen_task()
    case = select_height_case(REPO / "configs/task.json", case_id="height-ead66448086f5320")
    cfg = SimpleNamespace(rj45_task=source, plug=SimpleNamespace(init_state=SimpleNamespace()),
                          socket=SimpleNamespace(init_state=SimpleNamespace()))
    apply_case_overrides(cfg, source, derive_case_overrides(case, source))
    bench_path = tmp_path / "unit-bench.usda"
    bench = Usd.Stage.CreateNew(str(bench_path))
    root = UsdGeom.Xform.Define(bench, "/Bench").GetPrim()
    root_xform = UsdGeom.Xformable(root)
    root_xform.AddTranslateOp().Set(Gf.Vec3d(.55, 0, 0))
    root_xform.AddRotateXYZOp().Set(Gf.Vec3d(0, 0, 90))
    root_xform.AddScaleOp().Set(Gf.Vec3d(1, 1, 1))
    bench.SetDefaultPrim(root)
    mesh = UsdGeom.Mesh.Define(bench, "/Bench/Visuals/Mesh")
    mesh.CreatePointsAttr([(-.5, -.5, 0), (.5, -.5, 0), (0, .5, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    collider = UsdGeom.Cube.Define(bench, "/Bench/Collisions/Cube")
    collider.CreateSizeAttr(1.0)
    # Reproduce the canonical Seattle collision footprint under its root's
    # 90-degree Z rotation.  The local Y offset and dimensions preserve the
    # reported world-X front while local X controls world-Y width.
    collider.AddTranslateOp().Set(Gf.Vec3d(0, .1561, -.5))
    collider.AddScaleOp().Set(Gf.Vec3f(.91, 1.28, 1.0))
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    bench.GetRootLayer().Save()
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/envs/env_0")
    handle = prepare_runtime_bench(stage, "/World/envs/env_0", case,
        table_source_path=SOURCE / source["assets"]["table"], frozen_task=source,
        bench_asset=str(bench_path))
    report = handle.describe()
    assert report["canonical_simready"] is False
    assert report["bench_collision_min_world_m"][2] == pytest.approx(0)
    assert report["bench_runtime_x_shift_m"] == pytest.approx(.075)
    assert report["bench_configured_scale_xyz"][1] == pytest.approx(.65)
    assert report["bench_runtime_local_x_scale"] == pytest.approx(.9)
    assert report["bench_scale_xyz"] == pytest.approx((.9, .65, .4))
    assert report["bench_world_y_expansion_local_axis"] == (
        "x_due_to_canonical_90deg_z_rotation"
    )
    assert report["bench_collision_min_world_m"][1] < -.35
    assert report["bench_collision_max_world_m"][1] > .35
    assert report["bench_collision_min_world_m"][0] == pytest.approx(.377535)
    assert report["bench_translation_world_m"][0] == pytest.approx(
        report["bench_configured_position_world_m"][0] + .075
    )
    assert report["fixture_support_minimum_footprint_margin_m"] >= .009
    assert len(report["fixture_support_base_bounds"]) == 9
    for support in report["fixture_support_base_bounds"].values():
        assert support["minimum_world_m"][2] == pytest.approx(
            report["bench_collision_max_world_m"][2]
        )
        assert min(support["footprint_margins_m"]) >= .009
    assert report["plug_nest_top_world_m"] == pytest.approx(.68)
    assert report["assembly_target_support"] == (
        "free_space_no_static_rail_adapter_remains_held_by_gripper"
    )
    assert report["assembly_target_world_m"] == pytest.approx((.4, 0, .9))
    assert "/World/envs/env_0/HeightFixtures/Assembly/Rail" not in handle.collider_paths
    assert report["nest_source_immutable"] is True
    assert len(handle.collider_paths) >= 9
    for path in handle.collider_paths:
        prim = stage.GetPrimAtPath(path)
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        assert prim.GetAttribute("physxCollision:contactOffset").Get() == pytest.approx(2e-5)
    guides = [path for path in handle.collider_paths if "/CableGuide/" in path]
    assert len(guides) == 6
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for path in guides:
        cube = UsdGeom.Cube.Get(stage, path)
        assert UsdGeom.Xformable(cube).GetOrderedXformOps()[2].Get()[1] == pytest.approx(.0036)
        bound = cache.ComputeWorldBound(cube.GetPrim()).ComputeAlignedBox()
        assert (bound.GetMin()[0] + bound.GetMax()[0]) / 2 == pytest.approx(.4)
        assert bound.GetMax()[2] == pytest.approx(.68)
    lip_path = "/World/envs/env_0/HeightFixtures/CableTray/NegativeYRetainingLip"
    assert lip_path in handle.collider_paths
    lip_bound = cache.ComputeWorldBound(stage.GetPrimAtPath(lip_path)).ComputeAlignedBox()
    staging = report["cable_staging"]
    assert staging["straight_exit_link_count"] == 6
    assert lip_bound.GetMin()[1] == pytest.approx(
        staging["negative_y_retaining_lip"]["inner_edge_y_world_m"]
        - staging["negative_y_retaining_lip"]["thickness_m"]
    )
    assert lip_bound.GetMax()[1] == pytest.approx(
        staging["negative_y_retaining_lip"]["inner_edge_y_world_m"]
    )
    assert lip_bound.GetMin()[2] == pytest.approx(.68)
    assert lip_bound.GetMax()[2] == pytest.approx(.688)
    assert staging["negative_y_retaining_lip"]["constraint"] is False
    nest = stage.GetPrimAtPath("/World/envs/env_0/HeightFixtures/PlugSupport/Nest/pickup_nest")
    assert nest.IsA(UsdGeom.Cube)
    actual_plug = UsdGeom.Xform.Define(stage, "/World/envs/env_0/Plug").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(actual_plug)
    matches = [str(prim.GetPath()) for prim in stage.Traverse()
               if re.fullmatch(r"/World/envs/env_.*/Plug", str(prim.GetPath()))]
    assert matches == ["/World/envs/env_0/Plug"]
    rail = UsdGeom.Cube.Get(stage, "/World/envs/env_0/HeightFixtures/Adapter/Rail")
    assert UsdGeom.Xformable(rail).GetOrderedXformOps()[1].Get().GetLength() > 0


def test_staged_cable_is_a_free_exact_length_chain_above_the_tray():
    cfg = PhysicalCableConfig(table_top_z_m=.68)
    points = staged_cable_boundaries((.4, -.25637, .683575), (0, -1, 0), cfg)
    assert points.shape == (25, 3)
    increments = np.diff(points, axis=0)
    lengths = np.linalg.norm(increments, axis=1)
    assert lengths == pytest.approx(np.full(24, .35 / 24))
    assert points[:, 2] == pytest.approx(np.full(25, .683575))
    assert increments[:6] == pytest.approx(
        np.tile((0.0, -.35 / 24, 0.0), (6, 1))
    )
    assert increments[6, 0] > 0 and increments[6, 1] < 0
    assert increments[7:, 0] == pytest.approx(np.full(17, .35 / 24))
    assert increments[7:, 1] == pytest.approx(np.zeros(17))
    assert points[-1, 0] > .65 and points[-1, 1] < -.35
    with pytest.raises(ValueError, match="canonical"):
        staged_cable_boundaries((.4, -.25, .68), (0, 1, 0), cfg)
