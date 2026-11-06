from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from rby1_cable_assembly import physical_cable as MODULE
from rby1_cable_assembly import smoke


def _segment_distance(first_start, first_end, second_start, second_end):
    """Return the exact closest distance between two finite 3-D segments."""
    first = first_end - first_start
    second = second_end - second_start
    offset = first_start - second_start
    aa = float(np.dot(first, first))
    bb = float(np.dot(first, second))
    cc = float(np.dot(second, second))
    dd = float(np.dot(first, offset))
    ee = float(np.dot(second, offset))
    denominator = aa * cc - bb * bb
    small = 1.0e-15
    if denominator < small:
        first_numerator, first_denominator = 0.0, 1.0
        second_numerator, second_denominator = ee, cc
    else:
        first_numerator = bb * ee - cc * dd
        second_numerator = aa * ee - bb * dd
        first_denominator = second_denominator = denominator
        if first_numerator < 0.0:
            first_numerator, second_numerator, second_denominator = 0.0, ee, cc
        elif first_numerator > first_denominator:
            first_numerator, second_numerator, second_denominator = first_denominator, ee + bb, cc
    if second_numerator < 0.0:
        second_numerator = 0.0
        if -dd < 0.0:
            first_numerator = 0.0
        elif -dd > aa:
            first_numerator = first_denominator
        else:
            first_numerator, first_denominator = -dd, aa
    elif second_numerator > second_denominator:
        second_numerator = second_denominator
        if -dd + bb < 0.0:
            first_numerator = 0.0
        elif -dd + bb > aa:
            first_numerator = first_denominator
        else:
            first_numerator, first_denominator = -dd + bb, aa
    first_fraction = 0.0 if abs(first_numerator) < small else first_numerator / first_denominator
    second_fraction = 0.0 if abs(second_numerator) < small else second_numerator / second_denominator
    return float(np.linalg.norm(offset + first_fraction * first - second_fraction * second))


def test_table_length_moves_cable_from_the_floor_onto_the_table():
    config = MODULE.PhysicalCableConfig(link_count=96, total_length_m=2.0, radius_m=0.004, total_mass_kg=0.06,
                                 table_length_m=0.85, table_top_z_m=0.75)
    default = MODULE.PhysicalCableConfig(link_count=96, total_length_m=2.0, radius_m=0.004, total_mass_kg=0.06,
                                  table_top_z_m=0.75)
    arguments = dict(table_bounds_min=(0.45, -0.41, 0.0), table_bounds_max=(1.28, 0.41, 0.75))
    anchor = (0.55, -0.257, 0.754)
    longer = MODULE.tabletop_floor_boundaries(anchor, (0, -1, 0), config, **arguments)
    shorter = MODULE.tabletop_floor_boundaries(anchor, (0, -1, 0), default, **arguments)
    on_table = lambda points: int(np.sum(points[:, 2] > 0.75))
    assert on_table(longer) > on_table(shorter)


def test_far_edge_route_runs_straight_and_ends_on_the_floor():
    config = MODULE.PhysicalCableConfig(link_count=96, total_length_m=2.0, radius_m=0.004, total_mass_kg=0.06,
                                        table_route="far_edge", table_top_z_m=0.75)
    points = MODULE.tabletop_floor_boundaries(
        (0.55, -0.257, 0.754), (0, -1, 0), config,
        table_bounds_min=(0.45, -0.41, 0.0), table_bounds_max=(1.28, 0.41, 0.75),
    )
    on_table = points[points[:, 2] > 0.75]
    assert np.all(np.diff(on_table[:, 0]) >= -1e-12)
    assert on_table[:, 0].max() > 1.28
    assert np.all(points[:, 1] >= -0.3)
    assert points[-1, 2] == pytest.approx(0.004, abs=1e-9)
    assert points[-1, 0] > 1.28


def test_hanging_section_starts_plumb_so_it_does_not_collapse():
    config = MODULE.PhysicalCableConfig(link_count=96, total_length_m=2.0, radius_m=0.004, total_mass_kg=0.06,
                                        table_top_z_m=0.75)
    points = MODULE.tabletop_floor_boundaries(
        (0.55, -0.257, 0.754), (0, -1, 0), config,
        table_bounds_min=(0.45, -0.41, 0.0), table_bounds_max=(1.28, 0.41, 0.75),
    )
    below_table = np.flatnonzero((points[:, 2] < 0.75) & (points[:, 2] > 0.0041))
    column = points[below_table[0] - 1:below_table[-1] + 1]
    assert np.ptp(column[:, 0]) == pytest.approx(0.0, abs=1e-12)
    assert np.ptp(column[:-1, 1]) == pytest.approx(0.0, abs=1e-12)
    assert points[-1, 2] == pytest.approx(0.004, abs=1e-9)


@pytest.mark.parametrize("field,value", [("static_friction", -0.1), ("linear_damping", -1.0),
                                         ("angular_damping", float("nan")), ("table_length_m", 2.0)])
def test_cable_rejects_invalid_contact_and_staging_values(field, value):
    with pytest.raises(ValueError):
        MODULE.PhysicalCableConfig(link_count=96, total_length_m=2.0, radius_m=0.004, total_mass_kg=0.06, **{field: value})


def test_physical_contract_has_exact_mass_geometry_and_joint_counts():
    config = MODULE.PhysicalCableConfig()
    assert config.link_count == 24
    assert config.total_length_m == pytest.approx(0.35)
    assert config.radius_m == pytest.approx(0.0024)
    assert config.cylinder_height_m == pytest.approx(0.35 / 24 - 2 * 0.0024)
    assert config.link_mass_kg == pytest.approx(0.0105 / 24)
    assert config.link_mass_kg * 24 == pytest.approx(0.0105)
    assert config.prim_path == "/World/Cable"
    assert config.plug_prim_path == "/World/Plug"


def test_physical_contract_accepts_a_long_dense_cable_and_rejects_invalid_counts():
    config = MODULE.PhysicalCableConfig(
        link_count=96, total_length_m=2.0, radius_m=0.004, total_mass_kg=0.06
    )
    assert config.segment_length_m == pytest.approx(2.0 / 96)
    assert config.link_mass_kg * config.link_count == pytest.approx(0.06)
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            MODULE.PhysicalCableConfig(link_count=invalid)


@pytest.mark.parametrize("table_height", (0.68, 0.75, 0.82))
def test_tabletop_route_has_slack_hangs_outside_desk_and_contacts_floor(table_height):
    config = MODULE.PhysicalCableConfig(
        link_count=96,
        total_length_m=2.0,
        radius_m=0.004,
        total_mass_kg=0.06,
        table_top_z_m=table_height,
    )
    table_min = np.asarray((0.452535, -0.4095, 0.0))
    table_max = np.asarray((1.284535, 0.4095, table_height))
    anchor = np.asarray((0.55, -0.25637, table_height + config.radius_m + 0.0001))
    points = MODULE.tabletop_floor_boundaries(
        anchor,
        (0.0, -1.0, 0.0),
        config,
        table_bounds_min=table_min,
        table_bounds_max=table_max,
    )

    deltas = np.diff(points, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    centers = (points[:-1] + points[1:]) * 0.5
    axes = deltas / lengths[:, None]
    lowest = centers[:, 2] - np.abs(axes[:, 2]) * config.cylinder_height_m * 0.5 - config.radius_m
    tabletop_links = np.flatnonzero(centers[:, 2] >= table_height + config.radius_m - 1.0e-9)
    floor_links = np.flatnonzero(lowest <= config.contact_offset_m + 1.0e-5)

    assert points.shape == (97, 3)
    assert lengths == pytest.approx(np.full(96, config.segment_length_m), abs=1.0e-12)
    assert len(tabletop_links) >= 30
    assert np.ptp(points[tabletop_links, 0]) >= 0.25
    assert points[tabletop_links, 0].min() >= table_min[0] + config.radius_m
    assert points[tabletop_links, 0].max() <= table_max[0] - config.radius_m
    assert lowest[tabletop_links].min() >= table_height - 1.0e-9
    assert np.any((centers[:, 1] < table_min[1] - config.radius_m) & (centers[:, 2] < table_height))
    assert len(floor_links) * config.segment_length_m >= 0.30
    assert lowest.min() == pytest.approx(0.0, abs=1.0e-12)
    assert points[-1, 2] == pytest.approx(config.radius_m)
    nonadjacent_distances = [
        _segment_distance(points[i], points[i + 1], points[j], points[j + 1])
        for i in range(config.link_count)
        for j in range(i + 2, config.link_count)
    ]
    assert min(nonadjacent_distances) >= 2 * config.radius_m - 1.0e-12


def test_tabletop_route_rejects_wrong_exit_and_insufficient_length():
    config = MODULE.PhysicalCableConfig(
        link_count=24, total_length_m=0.35, radius_m=0.0024, table_top_z_m=0.75
    )
    kwargs = {
        "table_bounds_min": (0.452535, -0.4095, 0.0),
        "table_bounds_max": (1.284535, 0.4095, 0.75),
    }
    with pytest.raises(ValueError, match="canonical -Y"):
        MODULE.tabletop_floor_boundaries((0.55, -0.24, 0.7524), (1, 0, 0), config, **kwargs)
    with pytest.raises(ValueError, match="too short"):
        MODULE.tabletop_floor_boundaries((0.55, -0.24, 0.7524), (0, -1, 0), config, **kwargs)


def test_initial_chain_preserves_every_capsule_end_to_end_length():
    config = MODULE.PhysicalCableConfig()
    points = MODULE.initial_boundaries((0.5, 0.0, 0.79), (0.0, -1.0, 0.0), config)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert points.shape == (25, 3)
    assert np.isfinite(points).all()
    assert lengths == pytest.approx(np.full(24, config.segment_length_m), abs=1e-12)
    assert lengths.sum() == pytest.approx(0.35)
    assert points[-1, 0] > points[0, 0]


@pytest.mark.parametrize(
    ("anchor", "direction", "message"),
    [
        ((0.5, 0.0, 0.70), (0.0, -1.0, 0.0), "below"),
        ((0.5, 0.0, 0.79), (0.0, 0.0, 0.0), "non-zero"),
        ((0.5, 0.0, 0.79), (np.nan, -1.0, 0.0), "finite"),
    ],
)
def test_initial_boundaries_reject_invalid_floor_and_exit(anchor, direction, message):
    with pytest.raises(ValueError, match=message):
        MODULE.initial_boundaries(anchor, direction, MODULE.PhysicalCableConfig())


def test_explicit_straight_boundaries_are_exact_and_validation_rejects_drift():
    config = MODULE.PhysicalCableConfig(table_top_z_m=-10.0)
    points = MODULE.straight_boundaries((0.0, -0.5, 1.0), (1.0, 0.0, 0.0), config)
    assert points[:, 1:] == pytest.approx(np.tile((-0.5, 1.0), (25, 1)))
    assert np.diff(points[:, 0]) == pytest.approx(np.full(24, config.segment_length_m))
    points[8, 0] += 1.0e-5
    with pytest.raises(ValueError, match="end-to-end"):
        MODULE._validate_boundaries(points, config)


def test_tensor_view_order_fails_closed():
    class View:
        prim_paths = ["/B", "/A"]

    with pytest.raises(RuntimeError, match="order mismatch"):
        MODULE.assert_view_paths(View(), ["/A", "/B"])


def test_usd_session_layer_topology_and_straight_joint_frames():
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    plug = UsdGeom.Xform.Define(stage, "/World/Plug").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(plug)
    UsdPhysics.MassAPI.Apply(plug).CreateMassAttr(0.004)
    root_before = stage.GetRootLayer().ExportToString()
    config = MODULE.PhysicalCableConfig(table_top_z_m=-10.0)
    boundaries = MODULE.straight_boundaries((0.5, 0.0, 0.79), (1.0, 0.0, 0.0), config)
    handle = MODULE.author_physical_cable(
        stage, config.plug_prim_path, boundaries[0], (1.0, 0.0, 0.0), config,
        (0.5, 0.0, 0.79), boundaries,
    )
    assert stage.GetRootLayer().ExportToString() == root_before
    assert len(handle.link_paths) == 24 and len(handle.joint_paths) == 24
    cable_root = stage.GetPrimAtPath(config.prim_path)
    assert cable_root.GetCustomDataByKey("cable:physics_modified") is True
    assert UsdPhysics.MassAPI(plug).GetMassAttr().Get() == pytest.approx(0.004)
    for path in handle.link_paths:
        body = stage.GetPrimAtPath(path)
        assert body.HasAPI(UsdPhysics.RigidBodyAPI)
        assert "PhysxContactReportAPI" in body.GetMetadata("apiSchemas").explicitItems
        assert body.GetAttribute("physxContactReport:threshold").Get() == pytest.approx(0.0)
        assert body.GetAttribute("physxRigidBody:sleepThreshold").Get() == pytest.approx(0.0)
        assert UsdPhysics.MassAPI(body).GetMassAttr().Get() == pytest.approx(0.0004375)
        capsule = UsdGeom.Capsule.Get(stage, f"{path}/Collider")
        assert capsule.GetAxisAttr().Get() == UsdGeom.Tokens.y
        assert capsule.GetRadiusAttr().Get() == pytest.approx(0.0024)
        assert capsule.GetHeightAttr().Get() == pytest.approx(0.35 / 24 - 0.0048)
        orient = UsdGeom.Xformable(body).GetOrderedXformOps()[1].GetAttr()
        assert orient.GetTypeName() == "quatf"
    for path in handle.joint_paths:
        joint = UsdPhysics.SphericalJoint.Get(stage, path)
        assert joint.GetCollisionEnabledAttr().Get() is False
        assert joint.GetExcludeFromArticulationAttr().Get() is True
        body0 = stage.GetPrimAtPath(str(joint.GetBody0Rel().GetTargets()[0]))
        body1 = stage.GetPrimAtPath(str(joint.GetBody1Rel().GetTargets()[0]))
        matrix0 = UsdGeom.Xformable(body0).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        matrix1 = UsdGeom.Xformable(body1).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        anchor0 = matrix0.Transform(Gf.Vec3d(*joint.GetLocalPos0Attr().Get()))
        anchor1 = matrix1.Transform(Gf.Vec3d(*joint.GetLocalPos1Attr().Get()))
        # Joint frames are Vec3f/Quatf in USD; this bound covers only float schema quantization.
        assert Gf.GetLength(anchor0 - anchor1) < 1.0e-7


def test_handle_retains_shared_simulation_view_and_checks_order():
    class RigidView:
        def __init__(self, paths):
            self.prim_paths = paths

    class SimulationView:
        def __init__(self):
            self.calls = []

        def create_rigid_body_view(self, paths):
            self.calls.append(paths)
            return RigidView(paths)

    config = MODULE.PhysicalCableConfig()
    links = [f"/Cable/link_{index:02d}" for index in range(24)]
    handle = MODULE.PhysicalCableHandle(None, config, "/Plug", links, [], np.zeros((25, 3)), (0, 0, 0))
    simulation = SimulationView()
    assert handle.bind_simulation(simulation_view=simulation) is handle
    assert handle._simulation_view is simulation
    assert simulation.calls == [["/Plug", *links]]


def test_handle_describe_and_measure_use_dynamic_link_count_and_floor_geometry():
    config = MODULE.PhysicalCableConfig(
        link_count=2,
        total_length_m=0.20,
        radius_m=0.01,
        total_mass_kg=0.04,
        contact_offset_m=0.003,
    )
    handle = MODULE.PhysicalCableHandle(
        None,
        config,
        "/Plug",
        ["/Cable/link_00", "/Cable/link_01"],
        ["/J0", "/J1"],
        np.zeros((3, 3)),
        (0, 0, 0),
    )
    transforms = np.asarray(
        [
            (0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 1.0),
            (0.0, 0.05, 0.01, 0.0, 0.0, 0.0, 1.0),
            (0.0, 0.15, 0.01, 0.0, 0.0, 0.0, 1.0),
        ]
    )
    handle._view = SimpleNamespace(
        get_transforms=lambda: transforms,
        get_velocities=lambda: np.zeros((3, 6)),
        get_masses=lambda: np.asarray(((0.004,), (0.02,), (0.02,))),
    )

    description = handle.describe()
    measurement = handle.measure()
    assert description["model"].startswith("2_capsule")
    assert description["link_count"] == description["joint_count"] == 2
    assert measurement["lowest_point_z_m"] == pytest.approx(0.0)
    assert measurement["minimum_floor_gap_m"] == pytest.approx(0.0)
    assert measurement["floor_geometry_contact_link_count"] == 2
    assert measurement["floor_geometry_contact_link_indices"] == [0, 1]


def test_handle_can_create_tensor_view_without_unsupported_reset(monkeypatch):
    calls = []
    class SimulationView:
        def set_subspace_roots(self, path):
            calls.append(("roots", path))

        def create_rigid_body_view(self, paths):
            calls.append(("bodies", paths))
            return SimpleNamespace(prim_paths=paths)

    simulation = SimulationView()
    omni = ModuleType("omni")
    physics = ModuleType("omni.physics")
    tensors = ModuleType("omni.physics.tensors")
    def create_view(frontend):
        calls.append(("create", frontend))
        return simulation
    tensors.create_simulation_view = create_view
    omni.physics = physics
    physics.tensors = tensors
    for module in (omni, physics, tensors):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    links = [f"/Cable/link_{index:02d}" for index in range(24)]
    handle = MODULE.PhysicalCableHandle(None, MODULE.PhysicalCableConfig(), "/Plug", links, [], np.zeros((25, 3)), (0, 0, 0))
    assert handle.bind_simulation() is handle
    assert handle._simulation_view is simulation
    assert calls == [("create", "torch"), ("roots", "/"), ("bodies", ["/Plug", *links])]


def test_initial_boundaries_do_not_mutate_caller_exit_direction():
    config = MODULE.PhysicalCableConfig()
    direction = np.asarray((0.0, -2.0, 0.0), dtype=np.float64)
    before = direction.copy()
    MODULE.initial_boundaries((0.5, 0.0, 0.79), direction, config)
    np.testing.assert_array_equal(direction, before)


def test_deadline_parser_requires_timezone_and_normalizes_to_utc():
    with pytest.raises(argparse.ArgumentTypeError, match="timezone"):
        smoke._deadline_utc("2030-01-01T00:00:00")
    parsed = smoke._deadline_utc("2030-01-01T09:00:00+09:00")
    assert parsed == datetime(2030, 1, 1, tzinfo=timezone.utc)
    assert parsed.tzinfo is timezone.utc


def test_deadline_check_accepts_future_and_rejects_past():
    now = datetime.now(timezone.utc)
    assert smoke._deadline_ok(None)
    assert smoke._deadline_ok(now + timedelta(minutes=1))
    assert not smoke._deadline_ok(now - timedelta(minutes=1))


def test_smoke_help_does_not_require_isaac_runtime():
    result = subprocess.run(
        [sys.executable, "-m", "rby1_cable_assembly.smoke", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--output-dir" in result.stdout
    assert "--deadline-utc" in result.stdout


def test_expired_deadline_fails_before_isaac_import(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "smoke.py",
            "--output-dir",
            str(tmp_path),
            "--deadline-utc",
            "2000-01-01T00:00:00Z",
        ],
    )
    with pytest.raises(RuntimeError, match="already passed"):
        smoke.main()


def test_output_reservation_requires_a_fresh_directory(tmp_path):
    output = tmp_path / "runs" / "fresh"
    smoke._reserve_output_dir(output)
    assert output.is_dir()
    with pytest.raises(FileExistsError):
        smoke._reserve_output_dir(output)


def test_existing_smoke_evidence_is_rejected_before_isaac_import(monkeypatch, tmp_path):
    report = tmp_path / "report.json"
    report.write_text('{"passed":true}\n')
    monkeypatch.setattr(sys, "argv", ["smoke.py", "--output-dir", str(tmp_path)])
    with pytest.raises(FileExistsError):
        smoke.main()
    assert report.read_text() == '{"passed":true}\n'


def _right_edge_points(total_length_m=2.0, right_edge_run_m=0.0):
    config = MODULE.PhysicalCableConfig(
        link_count=96, total_length_m=total_length_m, radius_m=0.004, total_mass_kg=0.06,
        table_top_z_m=0.75, table_route="right_edge", right_edge_run_m=right_edge_run_m,
    )
    anchor = np.asarray((0.55, -0.264, 0.75 + config.radius_m + 0.0001))
    points = MODULE.tabletop_floor_boundaries(
        anchor, (0.0, -1.0, 0.0), config,
        table_bounds_min=(0.452535, -0.4095, 0.0), table_bounds_max=(1.284535, 0.4095, 0.75),
    )
    return config, anchor, points


def test_right_edge_route_leaves_straight_along_the_plug_axis_and_rests_on_the_floor():
    config, anchor, points = _right_edge_points()
    assert np.allclose(points[:, 0], anchor[0])
    on_table = points[points[:, 2] > 0.75]
    assert on_table[:, 1].min() < -0.4095 - config.radius_m
    assert np.all(np.diff(points[:, 1]) <= 1.0e-12)
    assert points[-1, 2] == pytest.approx(config.radius_m)
    assert np.linalg.norm(np.diff(points, axis=0), axis=1) == pytest.approx(config.segment_length_m)


def test_right_edge_route_refuses_a_cable_that_cannot_reach_the_floor():
    with pytest.raises(ValueError, match="too short"):
        _right_edge_points(total_length_m=0.9)


def _authored_cable(articulated):
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    plug = UsdGeom.Xform.Define(stage, "/World/Plug").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(plug)
    config = MODULE.PhysicalCableConfig(table_top_z_m=-10.0, articulated=articulated)
    boundaries = MODULE.straight_boundaries((0.5, 0.0, 0.79), (1.0, 0.0, 0.0), config)
    handle = MODULE.author_physical_cable(stage, config.plug_prim_path, boundaries[0], (1.0, 0.0, 0.0),
                                          config, (0.5, 0.0, 0.79), boundaries)
    return stage, handle


def _excluded_joints(stage, handle):
    from pxr import UsdPhysics

    return [UsdPhysics.Joint(stage.GetPrimAtPath(path)).GetExcludeFromArticulationAttr().Get()
            for path in handle.joint_paths]


def test_articulated_cable_keeps_only_the_plug_joint_maximal():
    from pxr import UsdPhysics

    stage, handle = _authored_cable(articulated=True)
    assert _excluded_joints(stage, handle) == [True] + [False] * (len(handle.joint_paths) - 1)
    root = stage.GetPrimAtPath(handle.link_paths[0])
    assert root.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert root.GetAttribute("physxArticulation:enabledSelfCollisions").Get() is True
    assert not stage.GetPrimAtPath(handle.link_paths[1]).HasAPI(UsdPhysics.ArticulationRootAPI)


def test_default_cable_stays_free_of_articulations():
    from pxr import UsdPhysics

    stage, handle = _authored_cable(articulated=False)
    assert all(_excluded_joints(stage, handle))
    assert not stage.GetPrimAtPath(handle.link_paths[0]).HasAPI(UsdPhysics.ArticulationRootAPI)


def test_right_edge_parallel_run_lengthens_the_tabletop_part_and_still_leaves_right():
    config, anchor, points = _right_edge_points(right_edge_run_m=0.45)
    on_table = points[points[:, 2] > 0.75]
    assert on_table[:, 0].max() - anchor[0] == pytest.approx(0.45, abs=config.segment_length_m)
    assert on_table[:, 1].min() < -0.4095
    assert on_table[:, 0].max() < 1.2845
    assert points[-1, 2] == pytest.approx(config.radius_m)
    _, _, straight = _right_edge_points()
    assert len(on_table) > 2 * len(straight[straight[:, 2] > 0.75])


def test_inertia_scale_authors_a_scaled_diagonal_only_when_requested():
    from pxr import Usd, UsdGeom, UsdPhysics

    def link_inertia(scale):
        stage = Usd.Stage.CreateInMemory()
        plug = UsdGeom.Xform.Define(stage, "/World/Plug").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(plug)
        config = MODULE.PhysicalCableConfig(table_top_z_m=-10.0, inertia_scale=scale)
        boundaries = MODULE.straight_boundaries((0.5, 0.0, 0.79), (1.0, 0.0, 0.0), config)
        handle = MODULE.author_physical_cable(stage, config.plug_prim_path, boundaries[0], (1.0, 0.0, 0.0),
                                              config, (0.5, 0.0, 0.79), boundaries)
        attribute = UsdPhysics.MassAPI(stage.GetPrimAtPath(handle.link_paths[3])).GetDiagonalInertiaAttr()
        return attribute.Get() if attribute.HasAuthoredValue() else None

    assert link_inertia(1.0) is None
    inertia = link_inertia(100.0)
    assert inertia[0] == pytest.approx(inertia[2])
    assert inertia[0] > inertia[1] > 0.0


def _cable_with_plug_joint(kind):
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    plug = UsdGeom.Xform.Define(stage, "/World/Plug").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(plug)
    config = MODULE.PhysicalCableConfig(table_top_z_m=-10.0, plug_joint=kind)
    boundaries = MODULE.straight_boundaries((0.5, 0.0, 0.79), (1.0, 0.0, 0.0), config)
    handle = MODULE.author_physical_cable(stage, config.plug_prim_path, boundaries[0], (1.0, 0.0, 0.0),
                                          config, (0.5, 0.0, 0.79), boundaries)
    return stage, handle


def test_compliant_plug_joint_uses_linear_drives_and_leaves_rotation_free():
    from pxr import UsdPhysics

    stage, handle = _cable_with_plug_joint("compliant")
    joint = stage.GetPrimAtPath(handle.joint_paths[0])
    assert not joint.IsA(UsdPhysics.SphericalJoint)
    for axis in ("transX", "transY", "transZ"):
        assert UsdPhysics.DriveAPI(joint, axis).GetStiffnessAttr().Get() == pytest.approx(1000.0)
    assert stage.GetPrimAtPath(handle.joint_paths[1]).IsA(UsdPhysics.SphericalJoint)


def test_detached_plug_joint_is_not_authored():
    stage, handle = _cable_with_plug_joint("none")
    assert not stage.GetPrimAtPath(handle.joint_paths[0]).IsValid()
    assert stage.GetPrimAtPath(handle.joint_paths[1]).IsValid()


def test_unknown_plug_joint_is_rejected():
    with pytest.raises(ValueError, match="plug joint must be"):
        MODULE.PhysicalCableConfig(plug_joint="glued")


def test_visual_tube_overlaps_its_neighbours_and_has_no_physics():
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, "/World/Plug").GetPrim())
    config = MODULE.PhysicalCableConfig(table_top_z_m=-10.0)
    handle = MODULE.author_physical_cable(stage, "/World/Plug", (0, 0, 1), (0, -1, 0), config)
    for path in handle.link_paths:
        tube = UsdGeom.Capsule.Get(stage, f"{path}/Visual")
        assert tube.GetHeightAttr().Get() == pytest.approx(config.segment_length_m)
        assert tube.ComputeVisibility() == UsdGeom.Tokens.invisible
        assert not tube.GetPrim().HasAPI(UsdPhysics.CollisionAPI)


def test_presentation_shows_a_plain_bench_and_the_tube_without_touching_colliders():
    from pxr import Usd, UsdGeom, UsdPhysics

    from rby1_cable_assembly.presentation_look import show_cable_tube, show_plain_bench

    stage = Usd.Stage.CreateInMemory()
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, "/World/Plug").GetPrim())
    config = MODULE.PhysicalCableConfig(table_top_z_m=-10.0, prim_path="/World/Cable")
    handle = MODULE.author_physical_cable(stage, "/World/Plug", (0, 0, 1), (0, -1, 0), config)
    visuals = UsdGeom.Xform.Define(stage, "/World/Bench/Visuals")
    collider = UsdGeom.Cube.Define(stage, "/World/Bench/Collisions/Cube")
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())

    show_plain_bench(stage, "/World/Bench", (0.45, -1.04, 0.0), (1.28, 0.41, 0.82))
    show_cable_tube(stage, "/World/Cable/Links")

    assert visuals.ComputeVisibility() == UsdGeom.Tokens.invisible
    assert collider.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    top = UsdGeom.Xformable(stage.GetPrimAtPath("/World/BaselinePresentationLooks/Bench/Top"))
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(top.GetPrim()).ComputeAlignedBox()
    assert box.GetMax()[2] == pytest.approx(0.82)
    assert box.GetMin()[1] == pytest.approx(-1.04)
    link = handle.link_paths[0]
    assert UsdGeom.Capsule.Get(stage, f"{link}/Collider").ComputeVisibility() == UsdGeom.Tokens.invisible
    assert UsdGeom.Capsule.Get(stage, f"{link}/Visual").ComputeVisibility() == UsdGeom.Tokens.inherited
    assert stage.GetPrimAtPath(f"{link}/Collider").HasAPI(UsdPhysics.CollisionAPI)

