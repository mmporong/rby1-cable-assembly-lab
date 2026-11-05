#!/usr/bin/env python3
"""Reusable PhysX rigid-link cable for the RBY1 assembly task.

The cable is intentionally a separate experimental condition: it changes the
physics topology and must be attached before the first simulation reset.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class PhysicalCableConfig:
    link_count: int = 24
    total_length_m: float = 0.35
    radius_m: float = 0.0024
    total_mass_kg: float = 0.0105
    contact_offset_m: float = 0.0003
    rest_offset_m: float = 0.0
    static_friction: float = 0.6
    dynamic_friction: float = 0.4
    restitution: float = 0.0
    solver_position_iterations: int = 24
    solver_velocity_iterations: int = 4
    linear_damping: float = 0.0
    angular_damping: float = 0.0
    table_length_m: float | None = None
    table_route: str = "hairpin"
    articulated: bool = False
    joint_armature: float = 0.0
    inertia_scale: float = 1.0
    gravity_enabled: bool = True
    plug_joint: str = "spherical"
    plug_joint_stiffness: float = 1000.0
    plug_joint_damping: float = 1.0
    right_edge_run_m: float = 0.0
    right_edge_fold_width_m: float = 0.0
    table_top_z_m: float = 0.75
    prim_path: str = "/World/Cable"
    plug_prim_path: str = "/World/Plug"

    def __post_init__(self) -> None:
        if isinstance(self.link_count, bool) or not isinstance(self.link_count, int) or self.link_count <= 0:
            raise ValueError("cable link count must be a positive integer")
        values = (self.total_length_m, self.radius_m, self.total_mass_kg, self.contact_offset_m)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("cable dimensions, mass and contact offset must be positive and finite")
        optional = (self.static_friction, self.dynamic_friction, self.linear_damping, self.angular_damping)
        if not all(math.isfinite(v) and v >= 0 for v in optional):
            raise ValueError("cable friction and damping must be non-negative and finite")
        if self.table_length_m is not None and not (
            math.isfinite(self.table_length_m) and 0 < self.table_length_m < self.total_length_m
        ):
            raise ValueError("cable table length must lie inside the total cable length")
        if self.segment_length_m <= 2 * self.radius_m:
            raise ValueError("capsule segment is too short for its radius")
        if self.plug_joint not in {"spherical", "compliant", "none"}:
            raise ValueError("plug joint must be spherical, compliant or none")
        if self.table_route not in {"hairpin", "far_edge", "right_edge"}:
            raise ValueError("cable table route must be hairpin, far_edge or right_edge")
        if not self.prim_path.startswith("/") or not self.plug_prim_path.startswith("/"):
            raise ValueError("USD prim paths must be absolute")

    @property
    def segment_length_m(self) -> float:
        return self.total_length_m / self.link_count

    @property
    def cylinder_height_m(self) -> float:
        return self.segment_length_m - 2 * self.radius_m

    @property
    def link_mass_kg(self) -> float:
        return self.total_mass_kg / self.link_count


def initial_boundaries(
    anchor: Sequence[float], exit_direction: Sequence[float], config: PhysicalCableConfig
) -> np.ndarray:
    """Return 25 equal-spaced endpoints in a gentle, initially slack curve."""
    anchor = np.array(anchor, dtype=np.float64, copy=True)
    exit_direction = np.array(exit_direction, dtype=np.float64, copy=True)
    if (
        anchor.shape != (3,)
        or exit_direction.shape != (3,)
        or not np.isfinite(anchor).all()
        or not np.isfinite(exit_direction).all()
    ):
        raise ValueError("anchor and exit direction must be finite three-vectors")
    norm = float(np.linalg.norm(exit_direction))
    if norm <= 1.0e-12:
        raise ValueError("exit direction must be non-zero")
    floor = config.table_top_z_m + config.radius_m
    if anchor[2] < floor:
        raise ValueError("cable anchor is below the configured table contact plane")
    exit_direction /= norm
    # Rotate gradually toward +X and down toward the table.  Each increment is
    # normalized independently, so every capsule retains its exact end length.
    points = [anchor.copy()]
    for index in range(config.link_count):
        t = index / max(config.link_count - 1, 1)
        target = np.asarray((0.78 * t, -(1.0 - 0.45 * t), -0.35 * math.sin(math.pi * t)))
        direction = (1.0 - min(t * 2.0, 1.0)) * exit_direction + min(t * 2.0, 1.0) * target
        direction /= np.linalg.norm(direction)
        next_point = points[-1] + config.segment_length_m * direction
        if next_point[2] < floor:
            horizontal = direction.copy()
            horizontal[2] = 0.0
            horizontal /= np.linalg.norm(horizontal)
            next_point = points[-1] + config.segment_length_m * horizontal
            next_point[2] = max(next_point[2], floor)
        points.append(next_point)
    return _validate_boundaries(points, config)


def straight_boundaries(
    anchor: Sequence[float], direction: Sequence[float], config: PhysicalCableConfig
) -> np.ndarray:
    anchor = np.asarray(anchor, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    if anchor.shape != (3,) or direction.shape != (3,) or not np.isfinite(anchor).all() or not np.isfinite(direction).all():
        raise ValueError("straight cable inputs must be finite three-vectors")
    norm = float(np.linalg.norm(direction))
    if norm <= 1.0e-12:
        raise ValueError("straight cable direction must be non-zero")
    distances = np.arange(config.link_count + 1, dtype=np.float64)[:, None] * config.segment_length_m
    return _validate_boundaries(anchor + distances * (direction / norm), config)


def tabletop_floor_boundaries(
    anchor: Sequence[float],
    exit_direction: Sequence[float],
    config: PhysicalCableConfig,
    *,
    table_bounds_min: Sequence[float],
    table_bounds_max: Sequence[float],
    floor_z_m: float = 0.0,
) -> np.ndarray:
    """Stage cable slack on a tabletop, down its -Y edge, and onto the floor."""
    anchor = np.asarray(anchor, dtype=np.float64)
    exit_direction = np.asarray(exit_direction, dtype=np.float64)
    minimum = np.asarray(table_bounds_min, dtype=np.float64)
    maximum = np.asarray(table_bounds_max, dtype=np.float64)
    if any(value.shape != (3,) or not np.isfinite(value).all() for value in (anchor, exit_direction, minimum, maximum)):
        raise ValueError("tabletop cable inputs must be finite three-vectors")
    if not np.all(maximum > minimum):
        raise ValueError("table bounds maximum must exceed minimum on every axis")
    if not math.isfinite(floor_z_m) or floor_z_m < minimum[2] - 1.0e-9:
        raise ValueError("floor height must be finite and no lower than the table bounds minimum")
    norm = float(np.linalg.norm(exit_direction))
    if norm <= 1.0e-12 or not np.allclose(exit_direction / norm, (0.0, -1.0, 0.0), atol=1.0e-8):
        raise ValueError("tabletop cable staging requires the canonical -Y exit direction")

    segment = config.segment_length_m
    table_z = float(maximum[2])
    contact_z = table_z + config.radius_m
    floor_contact_z = floor_z_m + config.radius_m
    if floor_contact_z >= contact_z:
        raise ValueError("floor contact plane must be below the tabletop contact plane")
    if not (minimum[0] + config.radius_m <= anchor[0] <= maximum[0] - config.radius_m
            and minimum[1] + config.radius_m <= anchor[1] <= maximum[1] - config.radius_m):
        raise ValueError("cable anchor must be inside the tabletop footprint")
    if anchor[2] < contact_z - 1.0e-9 or anchor[2] > contact_z + segment:
        raise ValueError("cable anchor must begin at the tabletop contact height")

    vertical_drop = anchor[2] - floor_contact_z
    vertical_links = max(1, math.ceil(vertical_drop / segment))
    if config.table_route == "far_edge":
        return _far_edge_boundaries(anchor, config, float(maximum[0]), vertical_drop, vertical_links)
    if config.table_route == "right_edge":
        return _right_edge_boundaries(anchor, config, float(minimum[1]), vertical_drop, vertical_links)
    minimum_floor_links = math.ceil(0.30 / segment)
    table_length_m = (min(0.80, config.total_length_m * 0.40)
                      if config.table_length_m is None else config.table_length_m)
    desired_table_links = round(table_length_m / segment)
    maximum_table_links = config.link_count - vertical_links - minimum_floor_links
    table_links = min(desired_table_links, maximum_table_links)
    if table_links < 12:
        raise ValueError("cable is too short to stage safely across the table, edge, and floor")

    edge_clearance = config.radius_m + max(config.contact_offset_m, 0.001)
    target_edge_y = float(minimum[1]) - edge_clearance
    lane_links = max(2, math.ceil((2 * config.radius_m + 0.02) / segment))
    second_lane_y = anchor[1] - 2 * lane_links * segment
    edge_links = max(1, math.ceil((second_lane_y - target_edge_y) / segment))
    lateral_links = table_links - edge_links - 2 * lane_links
    if edge_links <= 0 or lateral_links < 4:
        raise ValueError("tabletop footprint cannot hold the required cable slack")
    outbound_links = math.ceil(lateral_links * 0.58)
    return_links = lateral_links - outbound_links

    outbound_x = anchor[0] + outbound_links * segment
    return_x = outbound_x - return_links * segment
    if (outbound_x > maximum[0] - config.radius_m
            or return_x < minimum[0] + config.radius_m
            or second_lane_y < minimum[1] + config.radius_m):
        raise ValueError("tabletop footprint cannot hold the required cable slack")

    directions = (
        [(0.0, -1.0, 0.0)] * lane_links
        + [(1.0, 0.0, 0.0)] * outbound_links
        + [(0.0, -1.0, 0.0)] * lane_links
        + [(-1.0, 0.0, 0.0)] * return_links
        + [(0.0, -1.0, 0.0)] * edge_links
    )
    points = [anchor.copy()]
    for direction in directions:
        points.append(points[-1] + segment * np.asarray(direction))

    # A plumb column is the equilibrium of a hanging chain.  A slanted one starts
    # to collapse at once, and that falling mass whips the tabletop slack over
    # the edge however high the friction is.  Only the last link takes the
    # remainder of the height, which puts it on the floor without entering it.
    full_links = vertical_links - 1
    residual = vertical_drop - full_links * segment
    for _ in range(full_links):
        points.append(points[-1] + np.asarray((0.0, 0.0, -segment)))
    outward = math.sqrt(max(segment * segment - residual * residual, 0.0))
    points.append(points[-1] + np.asarray((0.0, -outward, -residual)))

    while len(points) < config.link_count + 1:
        points.append(points[-1] + np.asarray((0.0, -segment, 0.0)))
    return _validate_boundaries(points, config)


def _far_edge_boundaries(
    anchor: np.ndarray,
    config: PhysicalCableConfig,
    table_max_x: float,
    vertical_drop: float,
    vertical_links: int,
) -> np.ndarray:
    """Lay the cable flat with no fold: a short exit, then straight to the far +X edge.

    A fold lets the weight past the edge accelerate only a short free arm, which
    then whips the rest off the table. A straight run has no slack to unwind, so
    every tabletop link resists through friction from the first step.
    """

    segment = config.segment_length_m
    edge_x = table_max_x + config.radius_m + max(config.contact_offset_m, 0.001)
    lane_links = max(2, math.ceil((2 * config.radius_m + 0.02) / segment))
    run_links = max(1, math.ceil((edge_x - anchor[0]) / segment))
    floor_links = config.link_count - lane_links - run_links - vertical_links
    if floor_links < math.ceil(0.30 / segment):
        raise ValueError("cable is too short to reach the far edge and rest on the floor")
    points = [anchor.copy()]
    for _ in range(lane_links):
        points.append(points[-1] + segment * np.asarray((0.0, -1.0, 0.0)))
    for _ in range(run_links):
        points.append(points[-1] + segment * np.asarray((1.0, 0.0, 0.0)))
    full_links = vertical_links - 1
    residual = vertical_drop - full_links * segment
    for _ in range(full_links):
        points.append(points[-1] + np.asarray((0.0, 0.0, -segment)))
    outward = math.sqrt(max(segment * segment - residual * residual, 0.0))
    points.append(points[-1] + np.asarray((outward, 0.0, -residual)))
    while len(points) < config.link_count + 1:
        points.append(points[-1] + segment * np.asarray((1.0, 0.0, 0.0)))
    return _validate_boundaries(points, config)


def _right_edge_boundaries(
    anchor: np.ndarray,
    config: PhysicalCableConfig,
    table_min_y: float,
    vertical_drop: float,
    vertical_links: int,
) -> np.ndarray:
    """Run straight out of the plug's rear face to the -Y edge, then down to the floor.

    The cable leaves along the plug's own axis, so its tension pulls the plug
    back without twisting it in the grip.
    """

    segment = config.segment_length_m
    edge_y = table_min_y - config.radius_m - max(config.contact_offset_m, 0.001)
    run_links = max(1, math.ceil((anchor[1] - edge_y) / segment))
    # A run parallel to the edge adds tabletop friction against the hanging weight.
    parallel_links = math.ceil(config.right_edge_run_m / segment)
    # Tension dies out along the straight run, so slack can lie folded at the plug
    # end: the plug spends it while rising instead of dragging the whole run.
    fold_links = math.ceil(config.right_edge_fold_width_m / segment)
    lane_links = max(2, math.ceil((2 * config.radius_m + 0.02) / segment)) if fold_links else 0
    floor_links = config.link_count - run_links - parallel_links - vertical_links - 2 * fold_links
    if floor_links < math.ceil(0.20 / segment):
        raise ValueError("cable is too short to reach the right edge and rest on the floor")
    if fold_links and run_links <= 2 * lane_links:
        raise ValueError("right edge is too close to hold the cable fold")
    exit_links = run_links if parallel_links == 0 else max(1, run_links // 2)
    if fold_links:
        exit_links = lane_links
    points = [anchor.copy()]
    for _ in range(exit_links):
        points.append(points[-1] + np.asarray((0.0, -segment, 0.0)))
    for _ in range(parallel_links):
        points.append(points[-1] + np.asarray((segment, 0.0, 0.0)))
    for _ in range(fold_links):
        points.append(points[-1] + np.asarray((segment, 0.0, 0.0)))
    for _ in range(lane_links):
        points.append(points[-1] + np.asarray((0.0, -segment, 0.0)))
    for _ in range(fold_links):
        points.append(points[-1] + np.asarray((-segment, 0.0, 0.0)))
    for _ in range(run_links - exit_links - lane_links):
        points.append(points[-1] + np.asarray((0.0, -segment, 0.0)))
    full_links = vertical_links - 1
    residual = vertical_drop - full_links * segment
    for _ in range(full_links):
        points.append(points[-1] + np.asarray((0.0, 0.0, -segment)))
    outward = math.sqrt(max(segment * segment - residual * residual, 0.0))
    points.append(points[-1] + np.asarray((0.0, -outward, -residual)))
    while len(points) < config.link_count + 1:
        points.append(points[-1] + np.asarray((0.0, -segment, 0.0)))
    return _validate_boundaries(points, config)


def _validate_boundaries(points: Sequence[Sequence[float]], config: PhysicalCableConfig) -> np.ndarray:
    result = np.asarray(points, dtype=np.float64)
    if result.shape != (config.link_count + 1, 3) or not np.isfinite(result).all():
        raise ValueError(f"boundaries must have shape ({config.link_count + 1}, 3) and be finite")
    lengths = np.linalg.norm(np.diff(result, axis=0), axis=1)
    if not np.allclose(lengths, config.segment_length_m, rtol=0.0, atol=1.0e-10):
        raise ValueError("every cable boundary interval must equal the capsule end-to-end length")
    return result


def assert_view_paths(view: Any, expected_paths: Sequence[str]) -> None:
    actual = [str(path) for path in view.prim_paths]
    expected = [str(path) for path in expected_paths]
    if actual != expected:
        raise RuntimeError(f"tensor rigid-body order mismatch: expected {expected}, got {actual}")


def capsule_diagonal_inertia(config: PhysicalCableConfig) -> tuple[float, float, float]:
    """Scaled principal inertia of one link treated as a Y-axis rod."""

    mass = config.link_mass_kg
    transverse = mass * (config.segment_length_m ** 2 / 12.0 + config.radius_m ** 2 / 4.0)
    axial = 0.5 * mass * config.radius_m ** 2
    scale = config.inertia_scale
    return (transverse * scale, axial * scale, transverse * scale)


def _quat_y_to(direction: np.ndarray) -> tuple[float, float, float, float]:
    """Quaternion WXYZ rotating local +Y onto direction."""
    y = np.asarray((0.0, 1.0, 0.0))
    direction = direction / np.linalg.norm(direction)
    dot = float(np.dot(y, direction))
    if dot < -0.999999:
        return (0.0, 1.0, 0.0, 0.0)
    cross = np.cross(y, direction)
    q = np.asarray((1.0 + dot, *cross), dtype=np.float64)
    q /= np.linalg.norm(q)
    return tuple(float(v) for v in q)


def author_physical_cable(
    stage: Any,
    plug_path: str,
    anchor_world: Sequence[float],
    exit_world: Sequence[float],
    config: PhysicalCableConfig,
    plug_local_anchor: Sequence[float] = (0.0, 0.0, 0.0),
    boundaries: Sequence[Sequence[float]] | None = None,
) -> "PhysicalCableHandle":
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    points = initial_boundaries(anchor_world, exit_world, config) if boundaries is None else _validate_boundaries(boundaries, config)
    link_paths = [f"{config.prim_path}/Links/link_{i:02d}" for i in range(config.link_count)]
    joint_paths = [f"{config.prim_path}/Joints/plug_to_00"] + [
        f"{config.prim_path}/Joints/link_{i-1:02d}_to_{i:02d}" for i in range(1, config.link_count)
    ]
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        root = UsdGeom.Xform.Define(stage, config.prim_path).GetPrim()
        root.SetCustomDataByKey("cable:physics_modified", True)
        root.SetCustomDataByKey(
            "cable:model", f"{config.link_count}_capsule_passive_spherical_joint_cable"
        )
        material = UsdShade.Material.Define(stage, f"{config.prim_path}/PhysicsMaterial")
        physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics_material.CreateStaticFrictionAttr(config.static_friction)
        physics_material.CreateDynamicFrictionAttr(config.dynamic_friction)
        physics_material.CreateRestitutionAttr(config.restitution)
        for i, path in enumerate(link_paths):
            direction = points[i + 1] - points[i]
            center = (points[i + 1] + points[i]) * 0.5
            w, x, y, z = _quat_y_to(direction)
            body = UsdGeom.Xform.Define(stage, path)
            body.AddTranslateOp().Set(Gf.Vec3d(*center))
            body.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
            body_prim = body.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(body_prim)
            mass_api = UsdPhysics.MassAPI.Apply(body_prim)
            mass_api.CreateMassAttr(config.link_mass_kg)
            if config.inertia_scale != 1.0:
                mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*capsule_diagonal_inertia(config)))
            body_prim.AddAppliedSchema("PhysxContactReportAPI")
            body_prim.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
            body_prim.AddAppliedSchema("PhysxRigidBodyAPI")
            body_prim.CreateAttribute("physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
            body_prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(not config.gravity_enabled)
            body_prim.CreateAttribute("physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float).Set(config.linear_damping)
            body_prim.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(config.angular_damping)
            body_prim.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.UInt).Set(config.solver_position_iterations)
            body_prim.CreateAttribute("physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.UInt).Set(config.solver_velocity_iterations)
            capsule = UsdGeom.Capsule.Define(stage, f"{path}/Collider")
            capsule.CreateAxisAttr(UsdGeom.Tokens.y)
            capsule.CreateRadiusAttr(config.radius_m)
            capsule.CreateHeightAttr(config.cylinder_height_m)
            UsdPhysics.CollisionAPI.Apply(capsule.GetPrim()).CreateCollisionEnabledAttr(True)
            capsule.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
            capsule.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(config.contact_offset_m)
            capsule.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(config.rest_offset_m)
            UsdShade.MaterialBindingAPI.Apply(capsule.GetPrim()).Bind(material, materialPurpose="physics")
        half = config.segment_length_m * 0.5
        for i, joint_path in enumerate(joint_paths):
            if i == 0 and config.plug_joint == "none":
                continue
            if i == 0 and config.plug_joint == "compliant":
                joint = UsdPhysics.Joint.Define(stage, joint_path)
                for axis in ("transX", "transY", "transZ"):
                    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), axis)
                    drive.CreateTypeAttr("force")
                    drive.CreateStiffnessAttr(config.plug_joint_stiffness)
                    drive.CreateDampingAttr(config.plug_joint_damping)
                    drive.CreateTargetPositionAttr(0.0)
            else:
                joint = UsdPhysics.SphericalJoint.Define(stage, joint_path)
            if i == 0:
                body0 = plug_path
                local0 = tuple(float(value) for value in plug_local_anchor)
            else:
                body0, local0 = link_paths[i - 1], (0.0, half, 0.0)
            body1 = link_paths[i]
            joint.CreateBody0Rel().SetTargets([body0])
            joint.CreateBody1Rel().SetTargets([body1])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*local0))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, -half, 0.0))
            joint.CreateCollisionEnabledAttr(False)
            # Only the plug joint stays a maximal constraint: the plug is its own body.
            joint.CreateExcludeFromArticulationAttr(i == 0 or not config.articulated)
            if config.joint_armature > 0.0:
                joint.GetPrim().AddAppliedSchema("PhysxJointAPI")
                joint.GetPrim().CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float).Set(config.joint_armature)
            filtered = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(body0))
            filtered.CreateFilteredPairsRel().AddTarget(body1)
        if config.articulated:
            _make_links_an_articulation(stage.GetPrimAtPath(link_paths[0]), config)
    return PhysicalCableHandle(stage, config, plug_path, link_paths, joint_paths, points, plug_local_anchor)


def _make_links_an_articulation(root_link: Any, config: PhysicalCableConfig) -> None:
    """Solve the link chain in reduced coordinates instead of per-joint iterations."""

    from pxr import Sdf, UsdPhysics

    UsdPhysics.ArticulationRootAPI.Apply(root_link)
    root_link.AddAppliedSchema("PhysxArticulationAPI")
    root_link.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(True)
    root_link.CreateAttribute("physxArticulation:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
    root_link.CreateAttribute("physxArticulation:stabilizationThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
    root_link.CreateAttribute("physxArticulation:solverPositionIterationCount",
                              Sdf.ValueTypeNames.Int).Set(config.solver_position_iterations)
    root_link.CreateAttribute("physxArticulation:solverVelocityIterationCount",
                              Sdf.ValueTypeNames.Int).Set(config.solver_velocity_iterations)


class PhysicalCableHandle:
    def __init__(self, stage: Any, config: PhysicalCableConfig, plug_path: str, link_paths: list[str], joint_paths: list[str], boundaries: np.ndarray, plug_local_anchor: Sequence[float]) -> None:
        self.stage, self.config, self.plug_path = stage, config, plug_path
        self.link_paths, self.joint_paths, self.boundaries = link_paths, joint_paths, boundaries
        self.plug_local_anchor = np.asarray(plug_local_anchor, dtype=np.float64)
        self.physics_modified = True
        self._view = None
        self._simulation_view = None

    def describe(self) -> dict[str, Any]:
        return {"model": f"{self.config.link_count}_capsule_passive_unlimited_spherical_joint_cable", "physics_coupling": True,
                "physics_coupling_status": "authored_model_intent_unverified_until_smoke_passes",
                "physics_modified": True, "simulation_assumptions": True,
                "link_count": self.config.link_count, "joint_count": self.config.link_count,
                "total_length_m": self.config.total_length_m, "radius_m": self.config.radius_m,
                "total_mass_kg": self.config.total_mass_kg, "link_mass_kg": self.config.link_mass_kg,
                "plug_mass_kg": "unchanged", "plug_path": self.plug_path, "link_paths": self.link_paths,
                "joint_paths": self.joint_paths, "adjacent_collision": False, "nonadjacent_collision": True,
                "robot_and_table_collision": True,
                "joint_drive": None, "joint_limits": None, "capsule_axis": "Y",
                "damping": {"linear": self.config.linear_damping,
                            "angular": self.config.angular_damping},
                "table_length_m": self.config.table_length_m,
                "material": {"static_friction": self.config.static_friction,
                             "dynamic_friction": self.config.dynamic_friction,
                             "restitution": self.config.restitution},
                "contact_offsets_m": {"contact": self.config.contact_offset_m,
                                      "rest": self.config.rest_offset_m},
                "solver_iterations": {"position": self.config.solver_position_iterations,
                                      "velocity": self.config.solver_velocity_iterations}}

    def bind_simulation(self, frontend: str = "torch", simulation_view: Any | None = None) -> "PhysicalCableHandle":
        expected = [self.plug_path, *self.link_paths]
        if simulation_view is None:
            import omni.physics.tensors as tensors
            simulation_view = tensors.create_simulation_view(frontend)
            simulation_view.set_subspace_roots("/")
        self._simulation_view = simulation_view
        self._view = simulation_view.create_rigid_body_view(expected)
        assert_view_paths(self._view, expected)
        return self

    def measure(self, floor_z_m: float = 0.0) -> dict[str, Any]:
        if self._view is None:
            raise RuntimeError("bind_simulation() must be called after the first simulation reset")
        if not math.isfinite(floor_z_m):
            raise ValueError("floor height must be finite")
        def array(value: Any) -> np.ndarray:
            if hasattr(value, "detach"): value = value.detach().cpu()
            return np.asarray(value)
        transforms = array(self._view.get_transforms())
        velocities = array(self._view.get_velocities())
        masses = array(self._view.get_masses())
        if not all(np.isfinite(v).all() for v in (transforms, velocities, masses)):
            raise RuntimeError("non-finite physical cable tensor data")
        centers = transforms[1:, :3]
        def rotate_xyzw(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
            x, y, z, w = quaternion
            qvec = np.asarray((x, y, z))
            return vector + 2.0 * (w * np.cross(qvec, vector) + np.cross(qvec, np.cross(qvec, vector)))
        half = self.config.segment_length_m * 0.5
        plug_anchor = transforms[0, :3] + rotate_xyzw(transforms[0, 3:7], self.plug_local_anchor)
        lower = np.asarray([centers[i] + rotate_xyzw(transforms[i + 1, 3:7], np.asarray((0.0, -half, 0.0))) for i in range(self.config.link_count)])
        upper = np.asarray([centers[i] + rotate_xyzw(transforms[i + 1, 3:7], np.asarray((0.0, half, 0.0))) for i in range(self.config.link_count)])
        axes = np.asarray([
            rotate_xyzw(transforms[i + 1, 3:7], np.asarray((0.0, 1.0, 0.0)))
            for i in range(self.config.link_count)
        ])
        lowest_z = (
            centers[:, 2]
            - np.abs(axes[:, 2]) * self.config.cylinder_height_m * 0.5
            - self.config.radius_m
        )
        floor_gaps = lowest_z - floor_z_m
        proximity_tolerance = self.config.contact_offset_m + 1.0e-5
        floor_near = floor_gaps <= proximity_tolerance
        gaps = [float(np.linalg.norm(plug_anchor - lower[0]))]
        gaps.extend(float(np.linalg.norm(upper[i - 1] - lower[i])) for i in range(1, self.config.link_count))
        return {"finite": True, "body_count": int(transforms.shape[0]), "center_of_mass_m": np.average(centers, axis=0, weights=masses[1:].reshape(-1)).tolist(),
                "polyline_center_length_m": float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()),
                "max_joint_anchor_gap_m": float(max(gaps)), "max_linear_speed_m_s": float(np.linalg.norm(velocities[:, :3], axis=1).max()),
                "max_angular_speed_rad_s": float(np.linalg.norm(velocities[:, 3:], axis=1).max()),
                "plug_plus_cable_mass_kg": float(masses.sum()), "cable_mass_kg": float(masses[1:].sum()),
                "link_centers_m": np.round(centers, 4).tolist(),
                "lowest_point_z_m": float(lowest_z.min()),
                "floor_z_m": float(floor_z_m),
                "minimum_floor_gap_m": float(floor_gaps.min()),
                "floor_geometry_proximity_tolerance_m": float(proximity_tolerance),
                "floor_geometry_contact_link_count": int(np.count_nonzero(floor_near)),
                "floor_geometry_contact_link_indices": np.flatnonzero(floor_near).astype(int).tolist()}
