"""Allowlisted in-memory height cases layered over a verified frozen task."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

from .height_controller import LEGACY_PREGRASP_KEYS
from .assets import EXPECTED_FILES, file_sha256
from .layouts import generate_manifest, load_config


CONTROLLED_JOINT_ORDER = (
    *(f"torso_{index}" for index in range(6)),
    *(f"left_arm_{index}" for index in range(7)),
    *(f"right_arm_{index}" for index in range(7)),
)


CONNECTOR_EVALUATION_KEYS = ("assembled_depth_m", "max_depth_m", "max_lateral_error_m")
CONNECTOR_CONTROLLER_KEYS = ("left_gripper_grasp_magnitude_m", "right_gripper_grasp_magnitude_m",
                             "insert_timeout_s", "insertion_max_tracking_lead_m")


@dataclass(frozen=True)
class HeightCase:
    case_id: str
    split: str
    plug_support_top_world_m: tuple[float, float, float]
    adapter_support_top_world_m: tuple[float, float, float]
    assembly_frame_origin_world_m: tuple[float, float, float]
    pregrasp_clearance_m: float
    cable_model: dict[str, Any] | None = None
    height_ik: dict[str, Any] | None = None
    connector: dict[str, Any] | None = None

    @property
    def table_top_world_m(self) -> float:
        plug_z = self.plug_support_top_world_m[2]
        adapter_z = self.adapter_support_top_world_m[2]
        if not math.isclose(plug_z, adapter_z, rel_tol=0.0, abs_tol=1.0e-12):
            raise ValueError("tabletop task requires plug and adapter on one common surface")
        return plug_z


def select_height_case(config_path: str | Path, *, case_id: str | None = None,
                       split: str = "train", index: int | None = None) -> HeightCase:
    if split not in {"train", "dev", "eval"}:
        raise ValueError("unknown height split")
    records = generate_manifest(load_config(config_path))["splits"][split]
    if case_id is not None:
        matches = [case for case in records if case["case_id"] == case_id]
        if len(matches) != 1:
            raise ValueError("case is not in the selected split")
        record = matches[0]
    else:
        index = 0 if index is None else index
        if type(index) is not int or not 0 <= index < len(records):
            raise ValueError("height case index is outside the selected split")
        record = records[index]
    layout = record["layout"]
    config = load_config(config_path)
    return HeightCase(record["case_id"], split,
                      tuple(layout["plug_support_top_world_m"]),
                      tuple(layout["adapter_support_top_world_m"]),
                      tuple(layout["assembly_frame_origin_world_m"]),
                      float(layout["pregrasp_clearance_m"]),
                      deepcopy(config["cable_model"]),
                      deepcopy(config.get("height_ik")),
                      deepcopy(config.get("connector")))


def derive_case_overrides(case: HeightCase, frozen_task: dict[str, Any]) -> dict[str, Any]:
    if frozen_task.get("task_id") != "rj45-v1":
        raise ValueError("height overlays require the verified RJ45 task")
    geometry_path = Path(__file__).parents[2] / "configs/connector_geometry.json"
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    for name in ("plug", "socket"):
        record = geometry[name]
        if (record["unit"] != "m" or record["valid_for"]["sha256"] != EXPECTED_FILES[name][1]
                or len(record["value"]) != 2 or not all(math.isfinite(v) for v in record["value"])
                or record["value"][0] >= record["value"][1]):
            raise ValueError("connector geometry provenance does not match the frozen asset")
    plug_collider_min_z_m = geometry["plug"]["value"][0]
    socket_collider_min_z_m = geometry["socket"]["value"][0]
    connector = deepcopy(case.connector)
    if connector is not None:
        plug_collider_min_z_m = connector["plug_collider_min_z_m"]
        socket_collider_min_z_m = connector["socket_collider_min_z_m"]
        for key in ("plug_usd", "socket_usd"):
            path = geometry_path.parent / connector[key]
            connector[key] = str(path.resolve(strict=True))
            connector[key + "_sha256"] = file_sha256(path)
    initial_surface_clearance_m = 0.0001
    controller = frozen_task["controller"]
    initial_arm = controller["initial_clearance_joint_positions_rad"]
    if len(initial_arm) != 7:
        raise ValueError("source initial clearance must contain seven arm joints")
    preferred = [*controller["torso_work_joint_positions_rad"], *initial_arm, *initial_arm]
    if len(preferred) != 20:
        raise ValueError("source preferred torso/arm posture must have 20 joints")
    tuning = case.height_ik or {}
    align_preferred = list(preferred)
    for name, value in tuning.get("preferred_joint_overrides_rad", {}).items():
        preferred[CONTROLLED_JOINT_ORDER.index(name)] = float(value)
        align_preferred[CONTROLLED_JOINT_ORDER.index(name)] = float(value)
    align_overrides = tuning.get("align_preferred_joint_overrides_rad", {})
    for name, value in align_overrides.items():
        align_preferred[CONTROLLED_JOINT_ORDER.index(name)] = float(value)
    return {
        "case": asdict(case),
        "nominal_plug_initial_position_m": list(frozen_task["plug"]["initial_position_m"]),
        "plug_initial_position_m": [*case.plug_support_top_world_m[:2],
                                    case.table_top_world_m - plug_collider_min_z_m + initial_surface_clearance_m],
        "socket_initial_position_m": [*case.adapter_support_top_world_m[:2],
                                      case.adapter_support_top_world_m[2] - socket_collider_min_z_m
                                      + initial_surface_clearance_m],
        "assembly_socket_goal_m": list(case.assembly_frame_origin_world_m),
        "cable_reference_plane_z_m": case.table_top_world_m,
        "cable_model": deepcopy(case.cable_model),
        "plug_local_cable_anchor_m": (
            [0.0, -0.01637, sum(geometry["plug"]["value"]) / 2]
            if connector is None else list(connector["plug_local_cable_anchor_m"])
        ),
        "connector": connector,
        "scene_mode": "common_tabletop_floor_cable",
        "part_collider_local_min_z_m": {"plug": plug_collider_min_z_m,
                                         "socket": socket_collider_min_z_m},
        "initial_surface_clearance_m": initial_surface_clearance_m,
        "pregrasp_clearance_m": case.pregrasp_clearance_m,
        "removed_controller_keys": sorted(LEGACY_PREGRASP_KEYS.intersection(controller)),
        "height_coupled_ik": {
            "damping": float(controller.get("dls_damping", 0.1)),
            "max_joint_delta_rad": float(controller.get("max_joint_delta_rad", 0.005)),
            "nullspace_gain": float(tuning.get("nullspace_gain", 0.05)),
            "joint_limit_margin_rad": 1.0e-4,
            "workspace_torso_1_upper_rad": 0.94,
            "preferred_joint_positions_rad": preferred,
            "align_preferred_joint_positions_rad": align_preferred if align_overrides else None,
            "preferred_error_limit_rad": tuning.get("preferred_error_limit_rad"),
        },
        "pregrasp_distance_m": tuning.get("pregrasp_distance_m"),
        "grasp_frames": deepcopy(tuning.get("grasp_frames", {})),
        "dimension_source": "verified generated collider geometry local bounds",
        "connector_geometry_provenance": {"path": str(geometry_path), "sha256": file_sha256(geometry_path)},
        "assembly_height_semantics": "adapter root goal above the common tabletop",
        "cable_plane_semantics": "initial cable contacts the tabletop and ground plane",
    }


def _leaves(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    result = {}
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            result.update(_leaves(item, path))
        else:
            result[path] = item
    return result


def validate_allowlisted_diff(before: dict[str, Any], after: dict[str, Any]) -> None:
    old, new = _leaves(before), _leaves(after)
    exact = {"plug.initial_position_m", "socket.initial_position_m",
             "controller.assembly_socket_goal_m", "controller.pregrasp_above_height_m",
             "table.top_height_m", *(f"controller.{key}" for key in LEGACY_PREGRASP_KEYS),
             *(f"frames.{frame}.{field}" for frame in ("left_grasp", "right_grasp")
               for field in ("position_m", "quaternion_wxyz"))}
    if new.get("height_runtime_overlay.connector.name") is not None:
        exact |= {*(f"frames.{frame}.{field}" for frame in ("socket_entry", "plug_tip")
                    for field in ("position_m", "quaternion_wxyz")),
                  *(f"evaluation.{key}" for key in CONNECTOR_EVALUATION_KEYS),
                  *(f"controller.{key}" for key in CONNECTOR_CONTROLLER_KEYS)}
    prefixes = ("controller.height_coupled_ik.", "height_runtime_overlay.")
    absent = object()
    for path in old.keys() | new.keys():
        if old.get(path, absent) != new.get(path, absent) and path not in exact and not path.startswith(prefixes):
            raise ValueError("height override changed a protected task field: " + path)


def apply_case_overrides(cfg: Any, validated_task: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    if getattr(cfg, "rj45_task", None) is not validated_task:
        raise ValueError("configure and verify the unchanged frozen task before height overrides")
    before, updated = deepcopy(validated_task), deepcopy(validated_task)
    updated["plug"]["initial_position_m"] = list(overrides["plug_initial_position_m"])
    updated["socket"]["initial_position_m"] = list(overrides["socket_initial_position_m"])
    updated["table"]["top_height_m"] = overrides["cable_reference_plane_z_m"]
    updated["controller"]["assembly_socket_goal_m"] = list(overrides["assembly_socket_goal_m"])
    updated["controller"]["pregrasp_above_height_m"] = overrides["pregrasp_clearance_m"]
    for key in overrides["removed_controller_keys"]:
        if key not in LEGACY_PREGRASP_KEYS:
            raise ValueError("unsupported legacy controller removal")
        updated["controller"].pop(key, None)
    updated["controller"]["height_coupled_ik"] = deepcopy(overrides["height_coupled_ik"])
    for name, frame in overrides["grasp_frames"].items():
        if name not in {"left_grasp", "right_grasp"} or set(frame) != {"position_m", "quaternion_wxyz"}:
            raise ValueError("height grasp frames may only replace a full hand grasp frame")
        updated["frames"][name] = deepcopy(frame)
    connector = overrides.get("connector")
    if connector is not None:
        updated["frames"].update(deepcopy(connector["frames"]))
        updated["evaluation"].update(deepcopy(connector["evaluation"]))
        updated["controller"].update(deepcopy(connector["controller"]))
    updated["height_runtime_overlay"] = deepcopy(overrides)
    validate_allowlisted_diff(before, updated)
    validated_task.clear()
    validated_task.update(updated)
    cfg.plug.init_state.pos = tuple(overrides["plug_initial_position_m"])
    cfg.socket.init_state.pos = tuple(overrides["socket_initial_position_m"])
    cfg.assembly_socket_goal_m = tuple(overrides["assembly_socket_goal_m"])
    cfg.pregrasp_above_height_m = float(overrides["pregrasp_clearance_m"])
    if connector is not None:
        cfg.plug.spawn.usd_path = connector["plug_usd"]
        cfg.socket.spawn.usd_path = connector["socket_usd"]
        velocity_iterations = connector.get("solver_velocity_iterations")
        if velocity_iterations is not None:
            cfg.plug.spawn.rigid_props.solver_velocity_iteration_count = int(velocity_iterations)
            cfg.socket.spawn.rigid_props.solver_velocity_iteration_count = int(velocity_iterations)
        scene_velocity_limit = connector.get("scene_max_velocity_iterations")
        if scene_velocity_limit is not None:
            if not hasattr(cfg.sim.physx, "max_velocity_iteration_count"):
                raise ValueError("this Isaac Lab has no scene velocity iteration limit")
            cfg.sim.physx.max_velocity_iteration_count = int(scene_velocity_limit)
        solver_type = connector.get("scene_solver_type")
        if solver_type is not None:
            if int(solver_type) not in {0, 1} or not hasattr(cfg.sim.physx, "solver_type"):
                raise ValueError("scene solver type must be 0 (PGS) or 1 (TGS)")
            cfg.sim.physx.solver_type = int(solver_type)
        for key, value in connector["evaluation"].items():
            setattr(cfg, key, float(value))
        for key, value in connector["controller"].items():
            setattr(cfg, key, float(value))
    if overrides["pregrasp_distance_m"] is not None:
        cfg.pregrasp_distance_m = float(overrides["pregrasp_distance_m"])
    # The frozen loader cached these heights before the overlay; parts start upright.
    frames = overrides["grasp_frames"]
    if "left_grasp" in frames:
        cfg.left_grasp_center_above_object_m = float(frames["left_grasp"]["position_m"][2])
    if "right_grasp" in frames:
        cfg.right_grasp_center_above_object_m = float(frames["right_grasp"]["position_m"][2])
    return validated_task
