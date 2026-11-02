"""Runtime-only fixtures and SimReady bench for one admitted height candidate."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from .assets import EXPECTED_SIMREADY, file_sha256, usd_subtree_counts, validate_runtime_source_counts
from .height_task import HeightCase
from .physical_cable import PhysicalCableConfig
from .scene import _cube, _hide_collision_only_geometry, _reference, load_scene_config


NEST_PARTS = ("pickup_nest", "pickup_nest_plate", "pickup_locator_left",
              "pickup_locator_right", "pickup_locator_front")
HEIGHT_BENCH_X_SHIFT_M = 0.075
HEIGHT_BENCH_LOCAL_X_SCALE = 0.9
MINIMUM_SUPPORT_FOOTPRINT_MARGIN_M = 0.009
CABLE_STRAIGHT_EXIT_LINK_COUNT = 6


def staged_cable_boundaries(anchor, exit_direction, config: PhysicalCableConfig) -> np.ndarray:
    """Lay the free tail toward +X on a physical tray, without constraining it."""
    anchor = np.asarray(anchor, dtype=np.float64)
    exit_direction = np.asarray(exit_direction, dtype=np.float64)
    if anchor.shape != (3,) or not np.isfinite(anchor).all() or not np.allclose(exit_direction, (0, -1, 0), atol=1e-8):
        raise ValueError("height cable staging requires a finite anchor and canonical -Y exit")
    points = [anchor.copy()]
    side = np.asarray((1.0, 0.0, 0.0))
    for index in range(config.link_count):
        if index < CABLE_STRAIGHT_EXIT_LINK_COUNT:
            blend = 0.0
        else:
            blend = min((index - CABLE_STRAIGHT_EXIT_LINK_COUNT + 1) / 2.0, 1.0)
        direction = (1 - blend) * exit_direction + blend * side
        direction /= np.linalg.norm(direction)
        points.append(points[-1] + config.segment_length_m * direction)
    return np.asarray(points)


@dataclass
class RuntimeBench:
    collider_paths: tuple[str, ...]
    source_table_path: Path
    source_table_sha256: str
    report: dict[str, Any]

    def describe(self) -> dict[str, Any]:
        result = deepcopy(self.report)
        after = file_sha256(self.source_table_path)
        result["nest_source_sha256_after"] = after
        result["nest_source_immutable"] = self.source_table_sha256 == after
        if not result["nest_source_immutable"]:
            raise RuntimeError("source pickup nest changed during the rollout")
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
        raise ValueError("height fixtures require the single environment at world origin")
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
    runtime_bench_scale = (
        HEIGHT_BENCH_LOCAL_X_SCALE,
        configured_bench_scale[1],
        configured_bench_scale[2],
    )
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
    xyz = list(translation.Get())
    xyz[2] -= box.GetMin()[2]
    translation.Set(Gf.Vec3d(*xyz))
    cache.Clear()
    box = cache.ComputeWorldBound(collision_root).ComputeAlignedBox()
    if abs(box.GetMin()[2]) > 1e-6:
        raise RuntimeError("runtime bench collider is not on the ground plane")
    bench_top = float(box.GetMax()[2])

    colors = {"Plug": tuple(config["appearance"]["graphite_rgb"]),
              "Adapter": tuple(config["appearance"]["blue_rgb"]),
              "Assembly": tuple(config["appearance"]["graphite_rgb"])}
    source_stage = Usd.Stage.Open(str(source))
    source_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy])
    new_plug = [*case.plug_support_top_world_m[:2],
                case.plug_support_top_world_m[2] + float(frozen_task["plug"]["shaft_height_m"]) / 2]
    # The frozen task mapping already contains the new position.  Recover the
    # nominal nest reference from the verified source cube geometry instead.
    nest_prim = source_stage.GetPrimAtPath("/Table/pickup_nest")
    if not nest_prim.IsValid():
        raise RuntimeError("verified source table lacks its pickup nest")
    nest_box = source_cache.ComputeWorldBound(nest_prim).ComputeAlignedBox()
    nominal_plug_z = float(nest_box.GetMax()[2]) + float(frozen_task["plug"]["shaft_height_m"]) / 2
    # Source locator geometry may offset the nose pad along Y.  The canonical
    # nominal root is stored in the source task overlay before mutation.
    nominal = frozen_task["height_runtime_overlay"]["nominal_plug_initial_position_m"]
    if abs(nominal_plug_z - float(nominal[2])) > 2e-5:
        raise RuntimeError("source nest top and nominal plug underside disagree")
    delta = [new_plug[i] - float(nominal[i]) for i in range(3)]
    nest_root = UsdGeom.Xform.Define(stage, root + "/PlugSupport/Nest")
    nest_root.AddTranslateOp().Set(Gf.Vec3d(*delta))
    nest_paths = []
    for name in NEST_PARTS:
        original = source_stage.GetPrimAtPath(f"/Table/{name}")
        if not original.IsValid() or not original.HasAPI(UsdPhysics.CollisionAPI):
            raise RuntimeError("required source nest collider missing: " + name)
        path = root + "/PlugSupport/Nest/" + name
        prim = stage.DefinePrim(path)
        prim.GetReferences().AddReference(Sdf.Reference(str(source), f"/Table/{name}"))
        nest_paths.append(path)
    cache.Clear()
    actual_pad = cache.ComputeWorldBound(stage.GetPrimAtPath(nest_paths[0])).ComputeAlignedBox()
    if abs(actual_pad.GetMax()[2] - case.plug_support_top_world_m[2]) > 2e-5:
        raise RuntimeError("runtime plug pad top does not match the selected case")
    nest_bottom = min(cache.ComputeWorldBound(stage.GetPrimAtPath(p)).ComputeAlignedBox().GetMin()[2] for p in nest_paths)
    x, y = case.plug_support_top_world_m[:2]
    if nest_bottom <= bench_top:
        raise ValueError("plug nest is below the bench top")
    _cube(stage, root + "/PlugSupport/Column", (x, y, (bench_top + nest_bottom) / 2),
          (0.025, 0.025, nest_bottom - bench_top), colors["Plug"])
    for name, top in (("Adapter", case.adapter_support_top_world_m),):
        x, y, z = top
        if z <= bench_top:
            raise ValueError("part support is below the bench top")
        # Rear-center rail leaves both sides free for the parallel gripper.
        _cube(stage, f"{root}/{name}/Rail", (x, y + 0.01, (bench_top + z) / 2),
              (0.012, 0.044, z - bench_top), colors[name])
    cable_anchor = np.asarray(new_plug) + np.asarray((0.0, -0.01637, 0.0005))
    cable_config = PhysicalCableConfig(table_top_z_m=case.plug_support_top_world_m[2])
    layout = staged_cable_boundaries(cable_anchor, (0, -1, 0), cable_config)
    tail = layout[6:]
    minimum, maximum = tail.min(axis=0), tail.max(axis=0)
    tray_center = (minimum + maximum) / 2
    tray_top, slab = case.plug_support_top_world_m[2], 0.015
    tray_size = (float(maximum[0] - minimum[0] + 0.02), 0.05, slab)
    _cube(stage, root + "/CableTray/Top", (float(tray_center[0]), float(tray_center[1]), tray_top - slab / 2),
          tray_size, colors["Plug"])
    # The first links leave the connector toward -Y.  Keep the free tail from
    # rolling over that observed edge while leaving it unconstrained and easy
    # to lift out of the staging tray.
    tray_lip_height, tray_lip_thickness = 0.008, 0.004
    tray_negative_y_edge = float(tray_center[1]) - tray_size[1] / 2
    _cube(stage, root + "/CableTray/NegativeYRetainingLip",
          (float(tray_center[0]), tray_negative_y_edge - tray_lip_thickness / 2,
           tray_top + tray_lip_height / 2),
          (tray_size[0], tray_lip_thickness, tray_lip_height), colors["Plug"])
    if not box.GetMin()[0] < tray_center[0] < box.GetMax()[0] or not box.GetMin()[1] < tray_center[1] < box.GetMax()[1]:
        raise RuntimeError("cable staging column is outside the physical bench footprint")
    _cube(stage, root + "/CableTray/Column", (float(tray_center[0]), float(tray_center[1]), (bench_top + tray_top - slab) / 2),
          (0.035, 0.035, tray_top - slab - bench_top), colors["Plug"])
    guide_width = 0.0036
    for index in range(6):
        start, end = layout[index], layout[index + 1]
        center = (start + end) / 2
        direction = end - start
        height = tray_top - bench_top
        guide = UsdGeom.Cube.Define(stage, f"{root}/CableGuide/Rail_{index:02d}")
        guide.CreateSizeAttr(1.0)
        guide.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), (bench_top + tray_top) / 2))
        guide.AddRotateZOp().Set(math.degrees(math.atan2(direction[1], direction[0])))
        guide.AddScaleOp().Set(Gf.Vec3f(cable_config.segment_length_m, guide_width, height))
        guide.CreateDisplayColorAttr().Set([Gf.Vec3f(*colors["Plug"])])
        UsdPhysics.CollisionAPI.Apply(guide.GetPrim())
    support_paths = [
        root + "/PlugSupport/Column",
        root + "/Adapter/Rail",
        root + "/CableTray/Column",
        *(f"{root}/CableGuide/Rail_{index:02d}" for index in range(6)),
    ]
    support_base_bounds = {}
    support_margins = []
    cache.Clear()
    for path in support_paths:
        support_box = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedBox()
        support_min, support_max = support_box.GetMin(), support_box.GetMax()
        if abs(float(support_min[2]) - bench_top) > 2e-5:
            raise RuntimeError("height fixture support does not begin on the physical bench top")
        margins = (
            float(support_min[0] - box.GetMin()[0]),
            float(box.GetMax()[0] - support_max[0]),
            float(support_min[1] - box.GetMin()[1]),
            float(box.GetMax()[1] - support_max[1]),
        )
        if min(margins) < MINIMUM_SUPPORT_FOOTPRINT_MARGIN_M:
            raise RuntimeError("height fixture support base is outside the admitted bench footprint margin")
        support_margins.extend(margins)
        support_base_bounds[path] = {
            "minimum_world_m": list(support_min),
            "maximum_world_m": list(support_max),
            "footprint_margins_m": list(margins),
        }
    material = UsdShade.Material.Define(stage, root + "/FixturePhysicsMaterial")
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    contact = frozen_task["contact"]
    physics_material.CreateStaticFrictionAttr(float(contact["static_friction"]))
    physics_material.CreateDynamicFrictionAttr(float(contact["dynamic_friction"]))
    physics_material.CreateRestitutionAttr(float(contact["restitution"]))
    colliders = _colliders(stage, root)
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
        "bench_runtime_local_x_scale": HEIGHT_BENCH_LOCAL_X_SCALE,
        "bench_world_y_expansion_local_axis": "x_due_to_canonical_90deg_z_rotation",
        "bench_configured_position_world_m": list(configured_bench_position),
        "bench_runtime_x_shift_m": HEIGHT_BENCH_X_SHIFT_M,
        "bench_collision_min_world_m": list(box.GetMin()), "bench_collision_max_world_m": list(box.GetMax()),
        "fixture_support_base_bounds": support_base_bounds,
        "fixture_support_minimum_footprint_margin_m": min(support_margins),
        "fixture_support_required_footprint_margin_m": MINIMUM_SUPPORT_FOOTPRINT_MARGIN_M,
        "plug_nest_top_world_m": float(actual_pad.GetMax()[2]),
        "nest_source_path": str(source), "nest_source_sha256_before": source_sha,
        "nest_source_prims": [f"/Table/{p}" for p in NEST_PARTS],
        "static_contact_parameters": deepcopy(contact),
        "support_design": "source plug nest, narrow adapter supply rail, and cable staging",
        "assembly_target_support": "free_space_no_static_rail_adapter_remains_held_by_gripper",
        "assembly_target_world_m": list(case.assembly_frame_origin_world_m),
        "cable_staging": {"layout": "canonical -Y exit remains straight for six links before +X turn",
                          "straight_exit_link_count": CABLE_STRAIGHT_EXIT_LINK_COUNT,
                          "tray_supports_from_boundary_index": 6,
                          "tray_size_m": list(tray_size), "tray_top_world_m": tray_top,
                          "tray_center_xy_world_m": tray_center[:2].tolist(),
                          "negative_y_retaining_lip": {
                              "height_m": tray_lip_height,
                              "thickness_m": tray_lip_thickness,
                              "inner_edge_y_world_m": tray_negative_y_edge,
                              "constraint": False,
                          },
                          "near_connector_guide_rail_width_m": guide_width,
                          "near_connector_supported_segment_count": 6,
                          "tail_free": True, "constraint_to_tray": False},
        "cable_initial_reference_plane_z_m": case.plug_support_top_world_m[2],
        "static_fixtures_move_during_episode": False,
        "simulation_design_assumptions": True,
    })


def make_height_scene_env_type(base_cls: type, case: HeightCase) -> type:
    from isaacsim.core.utils.stage import get_current_stage
    from pxr import Usd, UsdGeom, UsdLux, UsdPhysics

    class HeightSceneEnv(base_cls):
        def height_cable_initial_boundaries(self, anchor, exit_direction, config):
            return staged_cable_boundaries(anchor, exit_direction, config)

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
