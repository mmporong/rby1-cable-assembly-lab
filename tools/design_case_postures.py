"""Solve one grasp and one alignment posture per height case from geometry alone.

The postures come from the same bounded IK and the same seeds for every case, so
no case gets values tuned on its own simulation result. Run from the repository
root with RBY1_FROZEN_SOURCE_ROOT set; the result goes to configs/dt_case_postures.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

import kinematics as K  # noqa: E402
from rby1_cable_assembly import layouts  # noqa: E402
from rby1_cable_assembly.height_task import CONTROLLED_JOINT_ORDER, select_height_case  # noqa: E402

TOOL_TO_GRASP_M = 0.2306
JOINT_MARGIN_RAD = 0.08
# A joint resting on one of these limits cuts the INSERT rate to a third. The margin
# only reaches the run with a preferred_error_limit_rad that lets the arm follow it.
ALIGN_JOINT_MARGIN_RAD = {"right_arm_1": 0.20, "left_arm_1": 0.20, "right_arm_5": 0.16, "left_arm_5": 0.16}
TORSO_1_LIMIT_RAD = 0.93
ROOT_ABOVE_TABLE_M = 0.00985 + 0.0001
SEATED_PLUG_Y_M = -0.031
ALIGNED_PLUG_Y_M = -0.055
POSITION_TOLERANCE_M = 5.0e-4
ORIENTATION_TOLERANCE_RAD = 2.0e-3
ORIENTATION_WEIGHT = 0.2
SEED = np.array([0, .7, -.6, .1, 0, 0, .2, .3, .1, -2.0, .65, 1.6, 0, .15, -.25, 0, -2.0, -.25, 1.6, 0], float)


def load_problem() -> tuple[K.Bimanual, np.ndarray, np.ndarray]:
    root = Path(os.environ["RBY1_FROZEN_SOURCE_ROOT"])
    joints = K.load_joints(str(root / "assets/cache/rby1/model_v_1_2_m.usd"))
    joints["torso_1"].upper = TORSO_1_LIMIT_RAD
    lower = np.array([joints[name].lower + JOINT_MARGIN_RAD for name in K.CONTROLLED])
    upper = np.array([joints[name].upper - JOINT_MARGIN_RAD for name in K.CONTROLLED])
    upper[1] = TORSO_1_LIMIT_RAD
    return K.Bimanual(joints), lower, upper


def grasp_frames() -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    override = json.loads((REPO / "configs/dt_tabletop_override.json").read_text(encoding="utf-8"))
    frames = override["height_ik"]["grasp_frames"]
    return (np.array(frames["right_grasp"]["position_m"]), np.array(frames["left_grasp"]["position_m"]),
            tuple(frames["left_grasp"]["quaternion_wxyz"]))


def hand_targets(socket: np.ndarray, plug: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    right, left, left_quaternion = grasp_frames()
    rotation = K.quat_wxyz_to_matrix(left_quaternion)
    return (K.transform(socket + left + rotation @ np.array([0, 0, TOOL_TO_GRASP_M]), left_quaternion),
            K.transform(plug + right + np.array([0, 0, TOOL_TO_GRASP_M]), (1, 0, 0, 0)))


def solve(model, lower, upper, targets, seeds, reference):
    left_target, right_target = targets

    def residual(q):
        left = model.forward(q, model.left_chain)[0]
        right = model.forward(q, model.right_chain)[0]
        return np.r_[left_target[:3, 3] - left[:3, 3],
                     ORIENTATION_WEIGHT * K.rotation_error(left_target[:3, :3], left[:3, :3]),
                     right_target[:3, 3] - right[:3, 3],
                     ORIENTATION_WEIGHT * K.rotation_error(right_target[:3, :3], right[:3, :3]),
                     0.002 * (q - reference)]

    best = None
    for seed in seeds:
        result = least_squares(residual, np.clip(seed, lower + 1e-6, upper - 1e-6), bounds=(lower, upper),
                               max_nfev=60, xtol=1e-7, ftol=1e-7)
        error = residual(result.x)[:12]
        position = float(np.linalg.norm(np.r_[error[:3], error[6:9]]))
        orientation = float(np.linalg.norm(np.r_[error[3:6], error[9:12]]) / ORIENTATION_WEIGHT)
        if best is None or position + orientation < best[1] + best[2]:
            best = (result.x, position, orientation)
        if position < POSITION_TOLERANCE_M and orientation < ORIENTATION_TOLERANCE_RAD:
            break
    return best


def align_bounds(lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tighten the joints that limit INSERT, on the side the arm approaches them from."""

    lower, upper = lower.copy(), upper.copy()
    for name, margin in ALIGN_JOINT_MARGIN_RAD.items():
        index = K.CONTROLLED.index(name)
        if name == "left_arm_1":
            lower[index] += margin - JOINT_MARGIN_RAD
        else:
            upper[index] -= margin - JOINT_MARGIN_RAD
    return lower, upper


def named(q: np.ndarray) -> dict[str, float]:
    return dict(zip(CONTROLLED_JOINT_ORDER, (float(value) for value in q.round(3))))


def design_case(model, lower, upper, table_z: float, assembly_z: float) -> dict:
    rng = np.random.default_rng(11)
    seeds = [SEED] + [np.clip(SEED + rng.normal(0, .5, 20), lower, upper) for _ in range(5)]
    root_z = table_z + ROOT_ABOVE_TABLE_M
    grasp = solve(model, lower, upper, hand_targets(np.array([.55, .24, root_z]), np.array([.55, -.24, root_z])),
                  seeds, SEED)
    socket = np.array([.55, 0, assembly_z])
    align_lower, align_upper = align_bounds(lower, upper)
    align = solve(model, align_lower, align_upper,
                  hand_targets(socket, np.array([.55, ALIGNED_PLUG_Y_M, assembly_z])),
                  [grasp[0], *seeds], grasp[0])
    seated = solve(model, align_lower, align_upper,
                   hand_targets(socket, np.array([.55, SEATED_PLUG_Y_M, assembly_z])),
                   [align[0]], align[0])
    return {
        "preferred_joint_overrides_rad": named(grasp[0]),
        "align_preferred_joint_overrides_rad": named(align[0]),
        "ik_error": {stage: {"position_m": round(result[1], 6), "orientation_rad": round(result[2], 6)}
                     for stage, result in (("grasp", grasp), ("align", align), ("seated", seated))},
    }


def main() -> None:
    model, lower, upper = load_problem()
    manifest = layouts.generate_manifest(layouts.load_config(REPO / "configs/task.json"))
    result = {}
    for split, records in manifest["splits"].items():
        for record in records:
            case = select_height_case(REPO / "configs/task.json", case_id=record["case_id"], split=split)
            result[record["case_id"]] = {"split": split, "table_z_m": case.plug_support_top_world_m[2],
                                         "assembly_z_m": case.assembly_frame_origin_world_m[2],
                                         **design_case(model, lower, upper, case.plug_support_top_world_m[2],
                                                       case.assembly_frame_origin_world_m[2])}
    path = REPO / "configs/dt_case_postures.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for case_id, entry in result.items():
        print(case_id, entry["split"], entry["table_z_m"], entry["assembly_z_m"], entry["ik_error"])


if __name__ == "__main__":
    main()
