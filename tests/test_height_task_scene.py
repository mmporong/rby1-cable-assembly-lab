from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from rby1_cable_assembly.height_task import (
    apply_case_overrides, derive_case_overrides, select_height_case, validate_allowlisted_diff,
)
from rby1_cable_assembly.height_scene import prepare_runtime_bench
import numpy as np


REPO = Path(__file__).parents[1]
SOURCE = Path(
    os.environ.get(
        "RBY1_FROZEN_SOURCE_ROOT",
        "/opt/homedata/rby1-storage/immutable-inputs/rj45-evidence-104721a",
    )
)


def frozen_task():
    return json.loads((SOURCE / "configs/tasks/rj45-v1.json").read_text())


def test_case_roots_use_collider_underside_and_keep_evaluation_protected():
    case = select_height_case(REPO / "configs/task.json", case_id="height-d21d92c7e9b84f96")
    task = frozen_task()
    before = deepcopy(task)
    overrides = derive_case_overrides(case, task)
    assert overrides["plug_initial_position_m"][2] == pytest.approx(0.6831750001)
    assert overrides["socket_initial_position_m"][2] == pytest.approx(0.6911000001)
    assert overrides["part_collider_local_min_z_m"] == pytest.approx(
        {"plug": -0.0030750001, "socket": -0.0110000001}
    )
    assert overrides["cable_model"] == {
        "link_count": 96, "total_length_m": 2.0, "radius_m": .004, "total_mass_kg": .06,
        "static_friction": 1.2, "dynamic_friction": 1.0, "table_route": "far_edge",
    }
    assert len(overrides["height_coupled_ik"]["preferred_joint_positions_rad"]) == 20
    cfg = SimpleNamespace(rj45_task=task, plug=SimpleNamespace(init_state=SimpleNamespace()),
                          socket=SimpleNamespace(init_state=SimpleNamespace()))
    assert apply_case_overrides(cfg, task, overrides) is task
    assert task["evaluation"] == before["evaluation"]
    assert task["contact"] == before["contact"]
    assert task["plug"]["initial_orientation_wxyz"] == before["plug"]["initial_orientation_wxyz"]
    assert cfg.assembly_socket_goal_m == (0.55, 0.0, 0.9)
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


def test_height_ik_tuning_changes_only_the_named_preferred_joint():
    case = select_height_case(REPO / "configs/task.json", case_id="height-d21d92c7e9b84f96")
    base = derive_case_overrides(case, frozen_task())["height_coupled_ik"]
    tuned_case = replace(case, height_ik={"nullspace_gain": 0.15,
                                          "preferred_joint_overrides_rad": {"right_arm_1": -0.6}})
    tuned = derive_case_overrides(tuned_case, frozen_task())["height_coupled_ik"]
    assert tuned["nullspace_gain"] == 0.15
    changed = [index for index, (a, b) in enumerate(zip(base["preferred_joint_positions_rad"],
                                                        tuned["preferred_joint_positions_rad"])) if a != b]
    assert changed == [14]
    assert tuned["preferred_joint_positions_rad"][14] == -0.6


def test_grasp_frames_replace_the_frozen_frames_and_refresh_cached_heights():
    case = select_height_case(REPO / "configs/task.json", case_id="height-d21d92c7e9b84f96")
    frame = {"position_m": [0.0, -0.019, 0.0303], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
    tuned = replace(case, height_ik={"grasp_frames": {"right_grasp": frame}})
    task = frozen_task()
    before = deepcopy(task)
    overrides = derive_case_overrides(tuned, task)
    cfg = SimpleNamespace(rj45_task=task, plug=SimpleNamespace(init_state=SimpleNamespace()),
                          socket=SimpleNamespace(init_state=SimpleNamespace()))
    apply_case_overrides(cfg, task, overrides)
    assert task["frames"]["right_grasp"] == frame
    assert task["frames"]["left_grasp"] == before["frames"]["left_grasp"]
    assert cfg.right_grasp_center_above_object_m == 0.0303
    validate_allowlisted_diff(before, task)
    bad = replace(case, height_ik={"grasp_frames": {"plug_tip": frame}})
    task = frozen_task()
    cfg.rj45_task = task
    with pytest.raises(ValueError):
        apply_case_overrides(cfg, task, derive_case_overrides(bad, task))


def test_pregrasp_gate_override_reaches_the_environment_config():
    case = select_height_case(REPO / "configs/task.json", case_id="height-d21d92c7e9b84f96")
    tuned = replace(case, height_ik={"pregrasp_distance_m": 0.001, "preferred_error_limit_rad": 0.008})
    task = frozen_task()
    overrides = derive_case_overrides(tuned, task)
    assert overrides["height_coupled_ik"]["preferred_error_limit_rad"] == 0.008
    cfg = SimpleNamespace(rj45_task=task, plug=SimpleNamespace(init_state=SimpleNamespace()),
                          socket=SimpleNamespace(init_state=SimpleNamespace()), pregrasp_distance_m=0.004)
    apply_case_overrides(cfg, task, overrides)
    assert cfg.pregrasp_distance_m == 0.001


def dt_connector():
    frame = {"position_m": [0.0, -0.0125, 0.02365], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
    return {
        "name": "dt-sealed-v1", "plug_usd": "connector_dt_plug.usda", "socket_usd": "connector_dt_socket.usda",
        "plug_collider_min_z_m": -0.00985, "socket_collider_min_z_m": -0.00985,
        "plug_local_cable_anchor_m": [0.0, -0.024, -0.00595],
        "frames": {"socket_entry": {"position_m": [0.0, -0.025, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]},
                   "plug_tip": {"position_m": [0.0, 0.024, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]},
                   "right_grasp": frame},
        "evaluation": {"assembled_depth_m": 0.018, "max_depth_m": 0.0195, "max_lateral_error_m": 0.0002},
        "controller": {"left_gripper_grasp_magnitude_m": 0.0074, "right_gripper_grasp_magnitude_m": 0.0064},
    }


def test_connector_replaces_assets_frames_and_only_listed_evaluation_limits():
    case = select_height_case(REPO / "configs/task.json", case_id="height-d21d92c7e9b84f96")
    tuned = replace(case, connector=dt_connector())
    task = frozen_task()
    before = deepcopy(task)
    overrides = derive_case_overrides(tuned, task)
    assert overrides["plug_initial_position_m"][2] == pytest.approx(0.68 + 0.00985 + 0.0001)
    assert overrides["connector"]["plug_usd_sha256"]
    cfg = SimpleNamespace(rj45_task=task, plug=SimpleNamespace(init_state=SimpleNamespace(), spawn=SimpleNamespace()),
                          socket=SimpleNamespace(init_state=SimpleNamespace(), spawn=SimpleNamespace()))
    apply_case_overrides(cfg, task, overrides)
    assert cfg.plug.spawn.usd_path.endswith("connector_dt_plug.usda")
    assert cfg.assembled_depth_m == 0.018
    assert cfg.right_gripper_grasp_magnitude_m == 0.0064
    assert task["evaluation"]["max_contact_force_n"] == before["evaluation"]["max_contact_force_n"]
    assert task["evaluation"]["max_orientation_error_rad"] == before["evaluation"]["max_orientation_error_rad"]
    validate_allowlisted_diff(before, task)
    task["evaluation"]["max_contact_force_n"] = 100
    with pytest.raises(ValueError):
        validate_allowlisted_diff(before, task)


def connector_runtime_cfg(task, physx):
    return SimpleNamespace(rj45_task=task, sim=SimpleNamespace(physx=physx),
                           plug=SimpleNamespace(init_state=SimpleNamespace(), spawn=SimpleNamespace()),
                           socket=SimpleNamespace(init_state=SimpleNamespace(), spawn=SimpleNamespace()))


def test_connector_may_set_scene_physx_values():
    case = select_height_case(REPO / "configs/task.json", case_id="height-d21d92c7e9b84f96")
    limited = replace(case, connector={**dt_connector(), "scene_physx": {"max_velocity_iteration_count": 1}})
    task = frozen_task()
    physx = SimpleNamespace(max_velocity_iteration_count=255)
    apply_case_overrides(connector_runtime_cfg(task, physx), task, derive_case_overrides(limited, task))
    assert physx.max_velocity_iteration_count == 1


def test_unknown_scene_physx_value_is_refused():
    case = select_height_case(REPO / "configs/task.json", case_id="height-d21d92c7e9b84f96")
    limited = replace(case, connector={**dt_connector(), "scene_physx": {"not_a_setting": 1}})
    task = frozen_task()
    with pytest.raises(ValueError, match="no PhysX setting named not_a_setting"):
        apply_case_overrides(connector_runtime_cfg(task, SimpleNamespace()), task, derive_case_overrides(limited, task))


def test_connector_collider_clearance_matches_the_design():
    plug = Usd.Stage.Open(str(REPO / "configs/connector_dt_plug.usda"))
    socket = Usd.Stage.Open(str(REPO / "configs/connector_dt_socket.usda"))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    box = lambda stage, path: cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedBox()
    nose = box(plug, "/Plug/Collision/nose")
    left, right = box(socket, "/Socket/Collision/wall_left"), box(socket, "/Socket/Collision/wall_right")
    bottom, top = box(socket, "/Socket/Collision/wall_bottom"), box(socket, "/Socket/Collision/wall_top")
    assert right.GetMin()[0] - nose.GetMax()[0] == pytest.approx(0.0003, abs=1e-7)
    assert nose.GetMin()[0] - left.GetMax()[0] == pytest.approx(0.0003, abs=1e-7)
    assert top.GetMin()[2] - nose.GetMax()[2] == pytest.approx(0.0003, abs=1e-7)
    assert nose.GetMin()[2] - bottom.GetMax()[2] == pytest.approx(0.0003, abs=1e-7)
    assert all(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in plug.GetPrimAtPath("/Plug/Collision").GetChildren())


def test_align_preference_is_separate_from_the_grasp_preference():
    case = select_height_case(REPO / "configs/task.json", case_id="height-d21d92c7e9b84f96")
    tuned = replace(case, height_ik={"preferred_joint_overrides_rad": {"right_arm_1": -0.6},
                                     "align_preferred_joint_overrides_rad": {"right_arm_0": -0.5}})
    block = derive_case_overrides(tuned, frozen_task())["height_coupled_ik"]
    assert block["preferred_joint_positions_rad"][14] == -0.6
    assert block["align_preferred_joint_positions_rad"][14] == -0.6
    assert block["align_preferred_joint_positions_rad"][13] == -0.5
    assert block["preferred_joint_positions_rad"][13] != -0.5
    plain = derive_case_overrides(case, frozen_task())["height_coupled_ik"]
    assert plain["align_preferred_joint_positions_rad"] is None


def test_unequal_surfaces_are_rejected_even_without_a_cable_model():
    from rby1_cable_assembly.height_task import HeightCase
    case = HeightCase("bad", "train", (.55, -.24, .68), (.55, .24, .75), (.55, 0, .9), .1)
    with pytest.raises(ValueError, match="common surface"):
        derive_case_overrides(case, frozen_task())


def test_recorded_geometry_matches_frozen_colliders_and_places_undersides_on_table():
    from rby1_cable_assembly.layouts import generate_manifest, load_config
    from rby1_cable_assembly.assets import EXPECTED_FILES, file_sha256
    records = json.loads((REPO / "configs/connector_geometry.json").read_text())
    for name, root_path in (("plug", "/Plug"), ("socket", "/Socket")):
        path = SOURCE / EXPECTED_FILES[name][0]
        assert file_sha256(path) == records[name]["valid_for"]["sha256"]
        stage = Usd.Stage.Open(str(path))
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy])
        boxes = [cache.ComputeWorldBound(prim).ComputeAlignedBox()
                 for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path))
                 if prim.HasAPI(UsdPhysics.CollisionAPI)]
        measured = [min(float(box.GetMin()[2]) for box in boxes),
                    max(float(box.GetMax()[2]) for box in boxes)]
        assert records[name]["value"] == pytest.approx(measured, abs=1e-12)
    manifest = generate_manifest(load_config(REPO / "configs/task.json"))
    for split, rows in manifest["splits"].items():
        for row in rows:
            case = select_height_case(REPO / "configs/task.json", case_id=row["case_id"], split=split)
            overrides = derive_case_overrides(case, frozen_task())
            for kind in ("plug", "socket"):
                underside = overrides[kind + "_initial_position_m"][2] + records[kind]["value"][0]
                assert underside - case.table_top_world_m == pytest.approx(.0001, abs=1e-12)


def write_unit_bench(tmp_path):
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
    return bench_path


def test_runtime_table_has_no_auxiliary_supports_and_stages_floor_contact_cable(tmp_path):
    source = frozen_task()
    case = select_height_case(REPO / "configs/task.json", case_id="height-d21d92c7e9b84f96")
    cfg = SimpleNamespace(rj45_task=source, plug=SimpleNamespace(init_state=SimpleNamespace()),
                          socket=SimpleNamespace(init_state=SimpleNamespace()))
    apply_case_overrides(cfg, source, derive_case_overrides(case, source))
    bench_path = write_unit_bench(tmp_path)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/envs/env_0")
    handle = prepare_runtime_bench(stage, "/World/envs/env_0", case,
        table_source_path=SOURCE / source["assets"]["table"], frozen_task=source,
        bench_asset=str(bench_path))
    report = handle.describe()
    assert report["canonical_simready"] is False
    assert report["bench_collision_min_world_m"][2] == pytest.approx(0)
    assert report["bench_collision_max_world_m"][2] == pytest.approx(.68)
    assert report["bench_runtime_x_shift_m"] == pytest.approx(.15)
    assert report["bench_configured_scale_xyz"][1] == pytest.approx(.65)
    assert report["bench_runtime_local_x_scale"] == pytest.approx(.9)
    assert report["bench_scale_xyz"] == pytest.approx((.9, .65, .68))
    assert report["bench_world_y_expansion_local_axis"] == (
        "x_due_to_canonical_90deg_z_rotation"
    )
    assert report["bench_collision_min_world_m"][1] < -.35
    assert report["bench_collision_max_world_m"][1] > .35
    assert report["bench_collision_min_world_m"][0] == pytest.approx(.452535)
    assert report["bench_translation_world_m"][0] == pytest.approx(
        report["bench_configured_position_world_m"][0] + .15
    )
    assert report["auxiliary_support_prim_paths"] == []
    assert report["support_design"] == (
        "parts rest on the common SimReady tabletop without auxiliary supports"
    )
    assert report["assembly_target_support"] == (
        "free_space_no_static_rail_adapter_remains_held_by_gripper"
    )
    assert report["assembly_target_world_m"] == pytest.approx((.55, 0, .9))
    assert report["table_source_immutable"] is True
    assert handle.collider_paths == ("/World/envs/env_0/HeightFixtures/SimReadyBench/Collisions/Cube",)
    for path in handle.collider_paths:
        prim = stage.GetPrimAtPath(path)
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        assert prim.GetAttribute("physxCollision:contactOffset").Get() == pytest.approx(2e-5)
    forbidden_names = ("PlugSupport", "Adapter/Rail", "CableTray", "CableGuide")
    assert not any(any(name in str(prim.GetPath()) for name in forbidden_names) for prim in stage.Traverse())
    points = np.asarray(report["cable_boundaries_world_m"])
    assert points.shape == (97, 3)
    increments = np.diff(points, axis=0)
    lengths = np.linalg.norm(increments, axis=1)
    assert lengths == pytest.approx(np.full(96, 2.0 / 96))
    assert points[0] == pytest.approx((.55, -.25637, .6840900001))
    assert points[-1, 2] == pytest.approx(.004)
    assert np.count_nonzero(np.isclose(points[:, 2], .004, atol=1e-10)) >= 10
    assert report["cable_staging"] == {
        "layout": "tabletop slack, table-edge drop, and floor-contact tail",
        "table_contact": True, "floor_contact": True, "tail_free": True,
        "auxiliary_tray": False,
    }


def test_right_edge_extension_keeps_the_left_edge_and_gives_the_cable_a_long_run(tmp_path):
    source = frozen_task()
    case = select_height_case(REPO / "configs/task.json", case_id="height-d21d92c7e9b84f96")
    cfg = SimpleNamespace(rj45_task=source, plug=SimpleNamespace(init_state=SimpleNamespace()),
                          socket=SimpleNamespace(init_state=SimpleNamespace()))
    apply_case_overrides(cfg, source, derive_case_overrides(case, source))
    overlay = source["height_runtime_overlay"]
    overlay["connector"] = {"bench_right_edge_y_m": -1.04}
    overlay["cable_model"]["table_route"] = "right_edge"
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/envs/env_0")
    report = prepare_runtime_bench(stage, "/World/envs/env_0", case,
        table_source_path=SOURCE / source["assets"]["table"], frozen_task=source,
        bench_asset=str(write_unit_bench(tmp_path))).describe()
    assert report["bench_collision_min_world_m"][1] == pytest.approx(-1.04)
    assert report["bench_collision_max_world_m"][1] == pytest.approx(.4095)
    assert report["bench_collision_max_world_m"][2] == pytest.approx(case.table_top_world_m)
    assert report["bench_collision_min_world_m"][0] == pytest.approx(.452535)
    points = np.asarray(report["cable_boundaries_world_m"])
    flat = points[np.isclose(points[:, 2], points[0, 2])]
    assert np.allclose(flat[:, 0], points[0, 0])
    assert np.ptp(flat[:, 1]) > .77
    assert points[-1, 2] == pytest.approx(report["cable_config"]["radius_m"])
