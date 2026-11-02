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
