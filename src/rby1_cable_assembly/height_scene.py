"""Runtime SimReady tabletop for one admitted height candidate."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from .assets import EXPECTED_SIMREADY, file_sha256, usd_subtree_counts, validate_runtime_source_counts
from .height_task import HeightCase
from .physical_cable import PhysicalCableConfig, tabletop_floor_boundaries
from .scene import _hide_collision_only_geometry, _reference, load_scene_config


HEIGHT_BENCH_X_SHIFT_M = 0.15
HEIGHT_BENCH_LOCAL_X_SCALE = 0.9


@dataclass
class RuntimeBench:
    collider_paths: tuple[str, ...]
    source_table_path: Path
    source_table_sha256: str
    report: dict[str, Any]

    def describe(self) -> dict[str, Any]:
        result = deepcopy(self.report)
        after = file_sha256(self.source_table_path)
        result["table_source_sha256_after"] = after
        result["table_source_immutable"] = self.source_table_sha256 == after
        if not result["table_source_immutable"]:
            raise RuntimeError("source table changed during the rollout")
        return result


def _colliders(stage, root_path):
    from pxr import Usd, UsdPhysics
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        raise RuntimeError("missing fixture root: " + root_path)
    return [prim for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
            if prim.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False]


def prepare_runtime_bench(stage, env_root: str, case: HeightCase, *,
                          table_source_path: str | Path, frozen_task: dict,
                          scene_config: str | Path | None = None,
                          bench_asset: str | None = None) -> RuntimeBench:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    config_path = Path(scene_config) if scene_config else Path(__file__).parents[2] / "configs/scene.json"
    config = load_scene_config(config_path)
    source = Path(table_source_path).resolve(strict=True)
    source_sha = file_sha256(source)
    origin = UsdGeom.Xformable(stage.GetPrimAtPath(env_root)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    if Gf.GetLength(origin.ExtractTranslation()) > 1e-9:
        raise ValueError("tabletop scene requires the single environment at world origin")
    root = f"{env_root}/HeightFixtures"
    bench_path = f"{root}/SimReadyBench"
    bench_uri = bench_asset or EXPECTED_SIMREADY["isaac_seattle_lab_table"]["verified_url"]
    configured_bench_position = tuple(config["simready"]["table_position_m"])
    shifted_bench_position = (
        configured_bench_position[0] + HEIGHT_BENCH_X_SHIFT_M,
        configured_bench_position[1],
        configured_bench_position[2],
    )
    bench = _reference(stage, bench_path, bench_uri, shifted_bench_position)
    scale = bench.GetAttribute("xformOp:scale")
    if not scale.IsValid():
        scale = UsdGeom.Xformable(bench).AddScaleOp(UsdGeom.XformOp.PrecisionDouble).GetAttr()
    configured_bench_scale = tuple(config["simready"]["table_scale_xyz"])
    runtime_bench_scale = [HEIGHT_BENCH_LOCAL_X_SCALE, configured_bench_scale[1],
                           configured_bench_scale[2]]
    scale.Set(Gf.Vec3d(*runtime_bench_scale))
    counts = usd_subtree_counts(stage, bench_path)
    if counts["meshes"] <= 0 or counts["active_colliders"] <= 0:
        raise RuntimeError("runtime bench references lack resolved meshes or collision geometry")
    # Collision proxies are editable only in this composed runtime layer.
    collision_root = stage.GetPrimAtPath(bench_path + "/Collisions")
    if not collision_root.IsValid():
        raise RuntimeError("Seattle bench collision hierarchy did not resolve")
    collision_root.SetInstanceable(False)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy])
    box = cache.ComputeWorldBound(collision_root).ComputeAlignedBox()
    translation = bench.GetAttribute("xformOp:translate")
    initial_height = float(box.GetMax()[2] - box.GetMin()[2])
    if not math.isfinite(initial_height) or initial_height <= 0:
        raise RuntimeError("runtime bench collider has invalid vertical extent")
    runtime_bench_scale[2] *= case.table_top_world_m / initial_height
    scale.Set(Gf.Vec3d(*runtime_bench_scale))
    cache.Clear()
    box = cache.ComputeWorldBound(collision_root).ComputeAlignedBox()
    right_edge_y = (frozen_task["height_runtime_overlay"].get("connector") or {}).get("bench_right_edge_y_m")
    if right_edge_y is not None:
        # Keep the left edge where it is, so only the cable's side of the table grows.
        left_edge_y = float(box.GetMax()[1])
        runtime_bench_scale[0] *= (left_edge_y - right_edge_y) / (left_edge_y - float(box.GetMin()[1]))
        scale.Set(Gf.Vec3d(*runtime_bench_scale))
        cache.Clear()
        box = cache.ComputeWorldBound(collision_root).ComputeAlignedBox()
        xyz = list(translation.Get())
        xyz[1] += left_edge_y - float(box.GetMax()[1])
        translation.Set(Gf.Vec3d(*xyz))
        cache.Clear()
        box = cache.ComputeWorldBound(collision_root).ComputeAlignedBox()
    xyz = list(translation.Get())
    xyz[2] -= float(box.GetMin()[2])
    translation.Set(Gf.Vec3d(*xyz))
    cache.Clear()
    box = cache.ComputeWorldBound(collision_root).ComputeAlignedBox()
    if abs(box.GetMin()[2]) > 1e-6:
        raise RuntimeError("runtime bench collider is not on the ground plane")
    bench_top = float(box.GetMax()[2])
    if abs(bench_top - case.table_top_world_m) > 2e-5:
        raise RuntimeError("runtime bench top does not match the selected common table height")
    for top in (case.plug_support_top_world_m, case.adapter_support_top_world_m):
        if abs(top[2] - bench_top) > 2e-5:
            raise RuntimeError("part surface does not match the physical bench top")
        if not (float(box.GetMin()[0]) < top[0] < float(box.GetMax()[0])
                and float(box.GetMin()[1]) < top[1] < float(box.GetMax()[1])):
            raise RuntimeError("part surface position is outside the physical bench footprint")

    overlay = frozen_task["height_runtime_overlay"]
    cable_config = PhysicalCableConfig(**overlay["cable_model"], table_top_z_m=bench_top)
    plug_position = np.asarray(overlay["plug_initial_position_m"], dtype=np.float64)
    plug_local_anchor = np.asarray(overlay["plug_local_cable_anchor_m"], dtype=np.float64)
    cable_anchor = plug_position + plug_local_anchor
    layout = tabletop_floor_boundaries(
        cable_anchor, (0.0, -1.0, 0.0), cable_config,
        table_bounds_min=tuple(box.GetMin()), table_bounds_max=tuple(box.GetMax()), floor_z_m=0.0,
    )
    material = UsdShade.Material.Define(stage, root + "/FixturePhysicsMaterial")
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    contact = frozen_task["contact"]
    physics_material.CreateStaticFrictionAttr(float(contact["static_friction"]))
    physics_material.CreateDynamicFrictionAttr(float(contact["dynamic_friction"]))
    physics_material.CreateRestitutionAttr(float(contact["restitution"]))
    colliders = _colliders(stage, bench_path)
    for prim in colliders:
        prim.AddAppliedSchema("PhysxCollisionAPI")
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(float(contact["contact_offset_m"]))
        prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(float(contact["rest_offset_m"]))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
    paths = tuple(str(p.GetPath()) for p in colliders)
    return RuntimeBench(paths, source, source_sha, {
        "case_id": case.case_id, "env_root": env_root, "collider_paths": list(paths),
        "bench_asset": bench_uri, "canonical_simready": bench_asset is None,
        "resolved_bench_geometry": counts, "bench_translation_world_m": xyz,
        "bench_scale_xyz": list(runtime_bench_scale),
        "bench_configured_scale_xyz": list(configured_bench_scale),
        "bench_runtime_local_x_scale": runtime_bench_scale[0],
        "bench_world_y_expansion_local_axis": "x_due_to_canonical_90deg_z_rotation",
        "bench_configured_position_world_m": list(configured_bench_position),
        "bench_runtime_x_shift_m": HEIGHT_BENCH_X_SHIFT_M,
        "bench_collision_min_world_m": list(box.GetMin()), "bench_collision_max_world_m": list(box.GetMax()),
        "table_source_path": str(source), "table_source_sha256_before": source_sha,
        "static_contact_parameters": deepcopy(contact),
        "support_design": "parts rest on the common SimReady tabletop without auxiliary supports",
        "auxiliary_support_prim_paths": [],
        "assembly_target_support": "free_space_no_static_rail_adapter_remains_held_by_gripper",
        "assembly_target_world_m": list(case.assembly_frame_origin_world_m),
        "cable_config": deepcopy(overlay["cable_model"]),
        "cable_boundaries_world_m": layout.tolist(),
        "plug_local_cable_anchor_m": plug_local_anchor.tolist(),
        "cable_staging": {"layout": "tabletop slack, table-edge drop, and floor-contact tail",
                          "table_contact": True, "floor_contact": True,
                          "tail_free": True, "auxiliary_tray": False},
        "cable_initial_reference_plane_z_m": bench_top,
        "static_fixtures_move_during_episode": False,
        "simulation_design_assumptions": True,
    })


def make_height_scene_env_type(base_cls: type, case: HeightCase) -> type:
    from isaacsim.core.utils.stage import get_current_stage
    from pxr import Usd, UsdGeom, UsdLux, UsdPhysics

    class HeightSceneEnv(base_cls):
        def height_cable_initial_boundaries(self, anchor, exit_direction, config):
            expected = PhysicalCableConfig(**case.cable_model, table_top_z_m=case.table_top_world_m)
            actual_model = (config.link_count, config.total_length_m, config.radius_m,
                            config.total_mass_kg, config.table_top_z_m)
            expected_model = (expected.link_count, expected.total_length_m, expected.radius_m,
                              expected.total_mass_kg, expected.table_top_z_m)
            if actual_model != expected_model:
                raise ValueError("runtime cable configuration differs from the selected tabletop case")
            return np.asarray(self._height_scene.report["cable_boundaries_world_m"], dtype=np.float64)

        def _extra_forbidden_static_filters(self):
            return self._height_scene.collider_paths

        def _setup_scene(self):
            if self.cfg.scene.num_envs != 1 or len(self.scene.env_prim_paths) != 1:
                raise ValueError("height case runtime supports exactly one environment")
            stage = get_current_stage()
            env_root = self.scene.env_prim_paths[0]
            self._height_scene = prepare_runtime_bench(stage, env_root, case,
                table_source_path=self.cfg.table.spawn.usd_path, frozen_task=self.cfg.rj45_task)
            super()._setup_scene()
            counts = {"robot": usd_subtree_counts(stage, env_root + "/Robot"),
                      "seattle_table": self._height_scene.report["resolved_bench_geometry"]}
            validate_runtime_source_counts(counts)
            self._height_scene.report["resolved_runtime_sources"] = counts
            old_root = stage.GetPrimAtPath(env_root + "/Table")
            disabled = []
            for prim in Usd.PrimRange(old_root):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                    disabled.append(str(prim.GetPath()))
            UsdGeom.Imageable(old_root).CreateVisibilityAttr().Set("invisible")
            replacements = {}
            obsolete = {self.scene.env_regex_ns + "/Table/top", env_root + "/Table/top"}
            for name, sensor in self._forbidden_load_sensors.items():
                if sensor.is_initialized:
                    raise RuntimeError("height contact filters must be set before sensor initialization")
                before = list(sensor.cfg.filter_prim_paths_expr)
                after = [path for path in before if path not in obsolete]
                for path in self._height_scene.collider_paths:
                    if path not in after:
                        after.append(path)
                if any(path in obsolete for path in after):
                    raise RuntimeError("obsolete table filter remains")
                sensor.cfg.filter_prim_paths_expr = after
                replacements[name] = {"before": before, "after": after}
            self._height_scene.report.update({"legacy_table_disabled_colliders": disabled,
                "contact_filter_replacements_before_binding": replacements,
                "forbidden_contact_force_n": self.cfg.forbidden_contact_force_n,
                "hard_contact_force_n": self.cfg.hard_contact_force_n})
            _hide_collision_only_geometry(stage, (env_root + "/Robot", env_root + "/Plug", env_root + "/Socket"))
            dome = UsdLux.DomeLight.Get(stage, "/World/Light")
            if dome:
                dome.CreateIntensityAttr(420.0)
                dome.CreateExposureAttr(-0.8)
            key = UsdLux.DistantLight.Define(stage, "/World/HeightKeyLight")
            key.CreateIntensityAttr(650.0)
            key.CreateAngleAttr(4.0)

        def height_scene_report(self):
            return self._height_scene.describe()

    return HeightSceneEnv
