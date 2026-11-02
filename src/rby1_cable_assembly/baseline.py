"""Nominal zero-residual RJ45 rollout with a resettable physical cable."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import traceback
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .assets import resolve_assets, source_snapshot
from .physical_cable import (
    PhysicalCableConfig,
    assert_view_paths,
    author_physical_cable,
)

ARTIFACT_TYPE = "nominal_zero_residual_rollout_with_physical_cable"
CONDITION = "frozen_rj45_v1_nominal_height_train_seed_bounded_reset_perturbation"
PLUG_LOCAL_CABLE_ANCHOR_M = (0.0, -0.01637, 0.0005)


def _deadline(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("deadline UTC must be ISO-8601") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("deadline UTC must include a timezone")
    return parsed.astimezone(UTC)


def _deadline_ok(value: datetime | None) -> bool:
    return value is None or datetime.now(UTC) <= value


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--deadline-utc", type=_deadline)
    parser.add_argument("--max-control-steps", type=int)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--require-success", action="store_true")
    parser.add_argument("--height-mode", choices=("nominal",), default="nominal")
    args = parser.parse_args()
    if args.max_control_steps is not None and args.max_control_steps <= 0:
        parser.error("--max-control-steps must be positive")
    if args.sample_every <= 0:
        parser.error("--sample-every must be positive")
    return args


def _load_nominal_contract(source_root: Path, height_mode: str) -> tuple[Path, dict[str, Any]]:
    if height_mode != "nominal":
        raise ValueError("height variation is not validated by the frozen nominal controller")
    assets = resolve_assets(source_root)
    path = assets.source_root / "configs/tasks/rj45-v1.json"
    task = json.loads(path.read_text(encoding="utf-8"))
    if task.get("task_id") != "rj45-v1" or task.get("data", {}).get("train_seed") is None:
        raise ValueError("baseline adapter requires frozen rj45-v1 with its train seed")
    if "cable dynamics" not in str(task.get("scope", "")):
        raise ValueError("frozen task no longer records its cable-dynamics boundary")
    return path, task


def _quat_y_to_xyzw(direction: Sequence[float]) -> np.ndarray:
    direction = np.asarray(direction, dtype=np.float64)
    if direction.shape != (3,) or not np.isfinite(direction).all():
        raise ValueError("link direction must be a finite three-vector")
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-12:
        raise ValueError("link direction must be non-zero")
    direction /= norm
    dot = float(np.dot((0.0, 1.0, 0.0), direction))
    if dot < -0.999999:
        return np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32)
    xyz = np.cross((0.0, 1.0, 0.0), direction)
    wxyz = np.asarray((1.0 + dot, *xyz), dtype=np.float64)
    wxyz /= np.linalg.norm(wxyz)
    return np.asarray((*wxyz[1:], wxyz[0]), dtype=np.float32)


def link_reset_transforms_xyzw(boundaries: Sequence[Sequence[float]]) -> np.ndarray:
    points = np.asarray(boundaries, dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("cable boundaries must have finite shape (N+1, 3)")
    directions = np.diff(points, axis=0)
    if np.any(np.linalg.norm(directions, axis=1) <= 1e-12):
        raise ValueError("cable boundaries contain a zero-length link")
    centers = ((points[:-1] + points[1:]) * 0.5).astype(np.float32)
    return np.concatenate((centers, np.stack([_quat_y_to_xyzw(v) for v in directions])), axis=1)


def _single_true(value: Any) -> bool:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    array = np.asarray(value)
    return array.size == 1 and bool(array.reshape(-1)[0])


def independent_success_from_snapshot(snapshot: dict[str, Any]) -> bool:
    return bool(
        _single_true(snapshot.get("terminal_mask"))
        and _single_true(snapshot.get("independent_eval_valid"))
        and _single_true(snapshot.get("independent_eval_success"))
    )


def _json_value(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
    if isinstance(value, np.ndarray):
        return value.item() if value.size == 1 else value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_json_value(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_source_unchanged(assets_before, assets_after, task_before, task_after) -> None:
    if assets_before != assets_after:
        raise RuntimeError("frozen source assets changed during rollout")
    if task_before != task_after:
        raise RuntimeError("frozen rj45 task config changed during rollout")


def write_link_reset_state(view, transforms, velocities, indices) -> None:
    """Write cable link state using the Isaac 5.1 required index arguments."""
    view.set_transforms(transforms, indices)
    view.set_velocities(velocities, indices)


def make_physical_cable_baseline_env_type(base_cls: type, task: dict[str, Any]) -> type:
    if not isinstance(base_cls, type) or task.get("task_id") != "rj45-v1":
        raise ValueError("physical cable baseline requires an environment type and rj45-v1")
    import torch
    from isaacsim.core.utils.stage import get_current_stage
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    class PhysicalCableBaselineEnv(base_cls):
        def _setup_scene(self) -> None:
            super()._setup_scene()
            if int(self.cfg.scene.num_envs) != 1 or len(self.scene.env_prim_paths) != 1:
                raise ValueError("physical cable baseline requires exactly one environment")
            stage = get_current_stage()
            env_root = self.scene.env_prim_paths[0]
            plug_path = f"{env_root}/Plug"
            plug = stage.GetPrimAtPath(plug_path)
            if not plug.IsValid() or not plug.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError("plug rigid body is unavailable before first reset")
            matrix = UsdGeom.Xformable(plug).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            anchor = matrix.Transform(Gf.Vec3d(*PLUG_LOCAL_CABLE_ANCHOR_M))
            direction = matrix.TransformDir(Gf.Vec3d(0.0, -1.0, 0.0)).GetNormalized()
            config = PhysicalCableConfig(
                prim_path=f"{env_root}/PhysicalCable", plug_prim_path=plug_path,
                table_top_z_m=float(task["table"]["top_height_m"]),
            )
            self._physical_cable = author_physical_cable(
                stage, plug_path, tuple(anchor), tuple(direction), config,
                plug_local_anchor=PLUG_LOCAL_CABLE_ANCHOR_M,
            )
            self._cable_authored_plug_position = np.asarray(matrix.ExtractTranslation(), dtype=np.float32)
            self._cable_authored_before_first_reset = True

        def __init__(self, cfg, render_mode=None, **kwargs):
            super().__init__(cfg, render_mode, **kwargs)
            view = self.sim.physics_sim_view
            if view is None or not view.is_valid:
                raise RuntimeError("first reset did not provide a valid physics tensor view")
            self._physical_cable.bind_simulation(simulation_view=view)
            self._cable_link_view = view.create_rigid_body_view(self._physical_cable.link_paths)
            assert_view_paths(self._cable_link_view, self._physical_cable.link_paths)
            self._cable_reset_transforms = torch.as_tensor(
                link_reset_transforms_xyzw(self._physical_cable.boundaries), device=self.device
            )
            self._cable_link_indices = torch.arange(
                len(self._physical_cable.link_paths), device=self.device, dtype=torch.int32
            )
            plug_quaternion_wxyz = task["plug"]["initial_orientation_wxyz"]
            self._cable_reset_plug_quaternion_xyzw = torch.tensor(
                (*plug_quaternion_wxyz[1:], plug_quaternion_wxyz[0]), device=self.device
            )
            self._cable_authored_plug_position = torch.as_tensor(
                self._cable_authored_plug_position, device=self.device
            )
            self._cable_reset_count = 0
            self._terminal_cable_measurement = None

        def _reset_cable_links(self) -> None:
            plug_transform = self.plug.root_physx_view.get_transforms()[0]
            if not torch.isfinite(plug_transform).all():
                raise RuntimeError("plug reset transform is non-finite")
            if not torch.allclose(
                plug_transform[3:], self._cable_reset_plug_quaternion_xyzw, atol=1e-6, rtol=0
            ):
                raise RuntimeError("nominal cable reset does not support plug orientation variation")
            transforms = self._cable_reset_transforms.clone()
            transforms[:, :3] += plug_transform[:3] - self._cable_authored_plug_position
            write_link_reset_state(
                self._cable_link_view,
                transforms,
                torch.zeros((len(self._physical_cable.link_paths), 6), device=self.device),
                self._cable_link_indices,
            )
            self._cable_reset_count += 1

        def _reset_idx(self, env_ids=None) -> None:
            super()._reset_idx(env_ids)
            if hasattr(self, "_cable_link_view"):
                self._reset_cable_links()

        def _get_dones(self):
            terminated, truncated = super()._get_dones()
            if bool(torch.any(terminated | truncated).item()):
                measurement = self._physical_cable.measure()
                self._terminal_cable_measurement = measurement
                snapshot = self.extras.get("terminal_snapshot")
                if isinstance(snapshot, dict):
                    snapshot["physical_cable"] = measurement
            return terminated, truncated

        def physical_cable_measurement(self) -> dict[str, Any]:
            return self._physical_cable.measure()

        def physical_cable_report(self) -> dict[str, Any]:
            return {**self._physical_cable.describe(), "condition": CONDITION,
                    "authored_before_first_reset": self._cable_authored_before_first_reset,
                    "episode_reset_supported": True, "reset_count": self._cable_reset_count,
                    "terminal_measurement": self._terminal_cable_measurement}

    PhysicalCableBaselineEnv.__name__ = f"PhysicalCableBaseline{base_cls.__name__}"
    PhysicalCableBaselineEnv.__qualname__ = PhysicalCableBaselineEnv.__name__
    return PhysicalCableBaselineEnv


def _run(args, source_root: Path, task_path: Path, task: dict[str, Any]) -> int:
    import torch
    source_src = source_root / "src"
    sys.path.insert(0, str(source_src))
    from rby1_assembly.experiment_contracts import apply_runtime_timing
    from rby1_assembly.isaac_env import Rby1AssemblyEnvCfg
    from rby1_assembly.rj45_env import configure_rj45_task, load_rj45_task

    assets = resolve_assets(source_root)
    before = source_snapshot(assets)
    task_sha256_before = hashlib.sha256(task_path.read_bytes()).hexdigest()
    loaded = load_rj45_task(task_path)
    if loaded.get("_config_sha256") != task_sha256_before:
        raise RuntimeError("rj45 task hash changed before runtime")
    cfg = Rby1AssemblyEnvCfg()
    apply_runtime_timing(cfg, json.loads((source_root / "configs/runtime.json").read_text()))
    cfg.seed, cfg.scene.num_envs, cfg.sim.device = int(task["data"]["train_seed"]), 1, args.device
    cfg.render_background = False
    env_type = make_physical_cable_baseline_env_type(configure_rj45_task(cfg, loaded, source_root), loaded)
    env = env_type(cfg)
    dt = float(cfg.sim.dt * cfg.decimation)
    maximum = args.max_control_steps or math.ceil(float(task["evaluation"]["timeout_s"]) / dt)
    actual_steps, last_snapshot, terminal, completed = 0, None, None, False
    terminal_observed = False
    initial, initial_object_poses, max_speed, max_gap = None, None, 0.0, 0.0
    try:
        env.reset()
        initial = env.physical_cable_measurement()
        initial_object_poses = torch.stack((
            torch.cat((env.socket.data.root_pos_w, env.socket.data.root_quat_w), dim=1),
            torch.cat((env.plug.data.root_pos_w, env.plug.data.root_quat_w), dim=1),
        ), dim=1).clone()
        with (args.output_dir / "cable-samples.jsonl").open("x", encoding="utf-8") as samples:
            for step in range(1, maximum + 1):
                if not _deadline_ok(args.deadline_utc):
                    raise RuntimeError("deadline UTC passed during nominal rollout")
                actions = torch.zeros((1, int(cfg.action_space)), device=env.device)
                _, _, terminated, truncated, extras = env.step(actions)
                actual_steps, last_snapshot = step, extras.get("terminal_snapshot")
                done = bool(torch.all(terminated | truncated).item())
                if done:
                    terminal_observed = True
                    terminal = last_snapshot
                if step % args.sample_every == 0 or bool(torch.any(terminated | truncated).item()):
                    measurement = last_snapshot.get("physical_cable") if isinstance(last_snapshot, dict) and "physical_cable" in last_snapshot else env.physical_cable_measurement()
                    max_speed = max(max_speed, float(measurement["max_linear_speed_m_s"]))
                    max_gap = max(max_gap, float(measurement["max_joint_anchor_gap_m"]))
                    samples.write(json.dumps({"control_step": step, **measurement}, allow_nan=False) + "\n")
                if done:
                    completed = independent_success_from_snapshot(terminal or {})
                    break
        after = source_snapshot(assets)
        task_sha256_after = hashlib.sha256(task_path.read_bytes()).hexdigest()
        verify_source_unchanged(before, after, task_sha256_before, task_sha256_after)
        report = {
            "schema_version": 1, "artifact_type": ARTIFACT_TYPE, "condition": CONDITION,
            "runtime_validated": actual_steps > 0,
            "controller": "frozen_scripted_reference_controller_with_zero_residual_action",
            "training_executed": False, "policy_checkpoint_loaded": False,
            "num_envs": 1, "seed": int(task["data"]["train_seed"]),
            "seed_source": "configs/tasks/rj45-v1.json:data.train_seed",
            "reset_position_noise_m": task["reset"]["position_noise_m"],
            "initial_object_order": ["socket", "plug"],
            "initial_object_poses_world_wxyz": initial_object_poses,
            "height_variation_executed": False,
            "terminal_observed": terminal_observed,
            "nominal_controller_task_success": completed,
            "full_height_varying_task_success": None,
            "actual_control_steps": actual_steps, "maximum_control_steps": maximum, "control_dt_s": dt,
            "terminal_evaluation": None if not isinstance(terminal, dict) else {
                "terminal_mask": terminal.get("terminal_mask"),
                "valid": terminal.get("independent_eval_valid"),
                "success": terminal.get("independent_eval_success"),
                "termination_reason_code": terminal.get("termination_reason_code"),
                "termination_reason_by_code": terminal.get("termination_reason_by_code"),
                "measurements": terminal.get("evaluation"),
            },
            "physical_cable": {**env.physical_cable_report(), "initial_measurement": initial,
                               "sampled_max_linear_speed_m_s": max_speed,
                               "sampled_max_joint_anchor_gap_m": max_gap},
            "source": {"root": str(source_root), "task_config": str(task_path),
                       "task_config_sha256_before": task_sha256_before,
                       "task_config_sha256_after": task_sha256_after,
                       "asset_hashes_before": before, "asset_hashes_after": after,
                       "immutable": before == after and task_sha256_before == task_sha256_after},
            "limitations": ["nominal source height with seeded bounded reset-position perturbation",
                            "height-varying reachability and torso waypoints are not executed",
                            "cable parameters are uncalibrated simulation assumptions",
                            "not a trained-policy evaluation"],
        }
        _write_json(args.output_dir / "report.json", report)
        return 2 if args.require_success and not completed else 0
    finally:
        env.close()


def main() -> int:
    args = _arguments()
    if not _deadline_ok(args.deadline_utc):
        raise RuntimeError("deadline UTC has already passed")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    task_path, task = _load_nominal_contract(args.source_root, args.height_mode)
    source_root = args.source_root.expanduser().resolve(strict=True)
    from isaaclab.app import AppLauncher
    app = AppLauncher({"headless": True, "device": args.device}).app
    exit_code = 1
    try:
        exit_code = _run(args, source_root, task_path, task)
        return exit_code
    except BaseException as error:
        traceback.print_exc()
        _write_json(args.output_dir / "failure.json", {"artifact_type": ARTIFACT_TYPE,
                    "status": "invalid", "error_type": type(error).__name__, "error": str(error),
                    "nominal_controller_task_success": None, "full_height_varying_task_success": None,
                    "training_executed": False})
        raise
    finally:
        try:
            import omni.kit.app
            omni.kit.app.get_app().post_quit(exit_code)
        finally:
            app.close()


if __name__ == "__main__":
    sys.exit(main())
