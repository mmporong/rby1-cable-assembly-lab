"""Deterministic layout proposals, distinct from physically admitted episodes."""

from __future__ import annotations

from copy import deepcopy
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping

from .physical_cable import PhysicalCableConfig


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _keys(value: Any, expected: set[str], name: str) -> None:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError(f"{name} has unsupported or missing parameters")


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return float(value)


def _xy(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{name} must be a two-element list")
    return tuple(_number(item, name) for item in value)


def _heights(value: Any, name: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError(f"{name} must contain at least two distinct height levels")
    heights = tuple(_number(item, name, positive=True) for item in value)
    if len(set(heights)) != len(heights):
        raise ValueError(f"{name} contains duplicate height levels")
    return tuple(sorted(heights))


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate only the proposal contract; IK, collisions and physics are separate gates."""
    data = deepcopy(dict(config))
    _keys({key: value for key, value in data.items() if key not in {"height_ik", "connector"}}, {
        "schema_version", "task_id", "units", "parameter_status", "coordinate_frame",
        "height_change", "base_mode", "cable_tail", "seed", "sources", "assembly",
        "split_counts", "cable_model", "controller_contract",
    }, "task configuration")
    if type(data.get("schema_version")) is not int or data["schema_version"] != 2:
        raise ValueError("unsupported layout schema_version")
    required = {
        "task_id": "rby1-tabletop-cable-mating-v2",
        "units": "SI",
        "parameter_status": "simulation_design_assumptions_not_measurements",
        "coordinate_frame": "world_z_up",
        "height_change": "between_episodes_common_table_height_stationary_during_episode",
        "base_mode": "fixed",
        "cable_tail": "free",
    }
    for key, expected in required.items():
        if data.get(key) != expected:
            raise ValueError(f"{key} must be {expected!r} for this task contract")
    seed = data.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    sources, assembly = data["sources"], data["assembly"]
    _keys(sources, {
        "plug_xy_m", "adapter_xy_m", "table_top_heights_m",
        "minimum_xy_separation_m", "pregrasp_clearance_m",
    }, "sources")
    _keys(assembly, {"xy_m", "heights_m"}, "assembly")
    plug_xy = _xy(sources["plug_xy_m"], "plug_xy_m")
    adapter_xy = _xy(sources["adapter_xy_m"], "adapter_xy_m")
    _xy(assembly["xy_m"], "assembly.xy_m")
    clearance = _number(sources["pregrasp_clearance_m"], "pregrasp_clearance_m", positive=True)
    minimum = _number(sources["minimum_xy_separation_m"], "minimum_xy_separation_m", positive=True)
    if math.dist(plug_xy, adapter_xy) < minimum:
        raise ValueError("supply positions are closer than minimum_xy_separation_m")
    levels = (_heights(sources["table_top_heights_m"], "table_top_heights_m"),
              _heights(assembly["heights_m"], "assembly.heights_m"))
    if not math.isfinite(max(max(group) for group in levels) + clearance):
        raise ValueError("height plus pregrasp clearance must remain finite")
    counts = data["split_counts"]
    _keys(counts, {"train", "dev", "eval"}, "split_counts")
    if any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in counts.values()):
        raise ValueError("split counts must be positive integers")
    total = math.prod(len(group) for group in levels)
    if sum(counts.values()) != total:
        raise ValueError("split counts must cover every height combination exactly once")
    tuning = data.get("height_ik", {})
    unknown_tuning = set(tuning) - {"nullspace_gain", "preferred_joint_overrides_rad",
                                    "align_preferred_joint_overrides_rad", "grasp_frames",
                                    "preferred_error_limit_rad", "pregrasp_distance_m"}
    if unknown_tuning:
        raise ValueError(f"unknown height_ik keys: {sorted(unknown_tuning)}")
    cable = data["cable_model"]
    optional_cable_keys = {"static_friction", "dynamic_friction", "linear_damping",
                           "angular_damping", "table_length_m", "table_route", "articulated",
                           "joint_armature", "right_edge_run_m", "right_edge_fold_width_m",
                           "inertia_scale", "gravity_enabled",
                           "plug_joint", "plug_joint_stiffness", "plug_joint_damping",
                           "solver_position_iterations",
                           "solver_velocity_iterations"}
    _keys({key: value for key, value in cable.items() if key not in optional_cable_keys},
          {"link_count", "total_length_m", "radius_m", "total_mass_kg"}, "cable_model")
    if isinstance(cable["link_count"], bool) or not isinstance(cable["link_count"], int):
        raise ValueError("link_count must be an integer")
    for key in ("total_length_m", "radius_m", "total_mass_kg"):
        _number(cable[key], key, positive=True)
    PhysicalCableConfig(**cable)
    expected_control = {
        "pickup_transport_torso": "reference_controller",
        "alignment_insertion": "reference_controller",
        "left_hand": "reference_adapter_stabilization",
        "reinforcement_learning": "optional_followup_after_baseline_validation",
        "whole_body_policy_learning": False,
    }
    control = data["controller_contract"]
    _keys(control, set(expected_control), "controller_contract")
    if (type(control["whole_body_policy_learning"]) is not bool
            or control != expected_control):
        raise ValueError("controller_contract differs from the baseline-first experiment")
    return data


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("task configuration must be a JSON object")
    return validate_config(value)


def generate_manifest(config: Mapping[str, Any], *, seed: int | None = None) -> dict[str, Any]:
    data = validate_config(config)
    if seed is not None:
        data["seed"] = seed
        data = validate_config(data)
    sources, assembly = data["sources"], data["assembly"]
    combinations = list(product(sorted(sources["table_top_heights_m"]),
                                sorted(assembly["heights_m"])))
    random.Random(data["seed"]).shuffle(combinations)
    splits: dict[str, list[dict[str, Any]]] = {}
    seen: set[str] = set()
    cursor = 0
    for split in ("train", "dev", "eval"):
        split_cases = []
        count = data["split_counts"][split]
        for table_z, assembly_z in combinations[cursor:cursor + count]:
            layout = {
                "table_top_world_m": table_z,
                "plug_support_top_world_m": [*sources["plug_xy_m"], table_z],
                "adapter_support_top_world_m": [*sources["adapter_xy_m"], table_z],
                "assembly_frame_origin_world_m": [*assembly["xy_m"], assembly_z],
                "pregrasp_clearance_m": sources["pregrasp_clearance_m"],
            }
            case_id = "height-" + hashlib.sha256(canonical_json(layout).encode()).hexdigest()[:16]
            if case_id in seen:
                raise ValueError("duplicate layout identity")
            seen.add(case_id)
            split_cases.append({
                "case_id": case_id,
                "layout": layout,
                "status": "proposal_requires_ik_collision_and_physics_admission",
            })
        splits[split] = split_cases
        cursor += count
    return {
        "schema_version": 2,
        "artifact_type": "layout_proposals_not_rollout_results",
        "task_id": data["task_id"],
        "config_sha256": hashlib.sha256(canonical_json(data).encode()).hexdigest(),
        "effective_config": data,
        "case_count": len(seen),
        "configuration_checks_passed": True,
        "physics_admitted": False,
        "ppo_trained": False,
        "splits": splits,
    }


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> None:
    """Write a new artifact without overwriting previous evidence."""
    payload = json.dumps(dict(manifest), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(payload)
