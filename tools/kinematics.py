#!/usr/bin/env python3
"""Offline RB-Y1 kinematics read from the frozen USD, for reachability checks without Isaac."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdPhysics

CONTROLLED = (
    *(f"torso_{i}" for i in range(6)),
    *(f"left_arm_{i}" for i in range(7)),
    *(f"right_arm_{i}" for i in range(7)),
)


def quat_wxyz_to_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def transform(position, quaternion) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = quat_wxyz_to_matrix(quaternion)
    matrix[:3, 3] = position
    return matrix


def axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s, v = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [c + x * x * v, x * y * v - z * s, x * z * v + y * s],
        [y * x * v + z * s, c + y * y * v, y * z * v - x * s],
        [z * x * v - y * s, z * y * v + x * s, c + z * z * v],
    ]
    return matrix


def rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """World-frame rotation vector taking current onto target."""

    relative = target @ current.T
    angle = np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))
    if angle < 1e-9:
        return np.zeros(3)
    vector = np.array([relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0],
                       relative[1, 0] - relative[0, 1]])
    return vector * angle / (2 * np.sin(angle))


@dataclass
class Joint:
    name: str
    parent: str
    child: str
    origin: np.ndarray
    child_offset: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


def _frame(position, rotation) -> np.ndarray:
    imaginary = rotation.GetImaginary()
    return transform(tuple(position), (rotation.GetReal(), imaginary[0], imaginary[1], imaginary[2]))


def load_joints(usd_path: str | Path) -> dict[str, Joint]:
    stage = Usd.Stage.Open(str(usd_path))
    result: dict[str, Joint] = {}
    axes = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not body0 or not body1:
            continue
        lower, upper = joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()
        result[prim.GetName()] = Joint(
            prim.GetName(), body0[0].name, body1[0].name,
            _frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
            np.linalg.inv(_frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())),
            np.asarray(axes[joint.GetAxisAttr().Get()]),
            float(np.radians(lower if lower is not None else -180.0)),
            float(np.radians(upper if upper is not None else 180.0)),
        )
    return result


class Bimanual:
    """Two serial chains sharing six torso joints, in the controlled joint order."""

    def __init__(self, joints: dict[str, Joint], base_world: np.ndarray | None = None):
        self.joints = [joints[name] for name in CONTROLLED]
        self.base_world = np.eye(4) if base_world is None else base_world
        self.left_chain = list(range(13))
        self.right_chain = [*range(6), *range(13, 20)]

    def forward(self, q: np.ndarray, chain: list[int]):
        """Return the tip transform plus each joint's world origin and world axis."""

        current = self.base_world.copy()
        origins, axes = [], []
        for index in chain:
            joint = self.joints[index]
            frame = current @ joint.origin
            origins.append(frame[:3, 3].copy())
            axes.append(frame[:3, :3] @ joint.axis)
            current = frame @ axis_rotation(joint.axis, q[index]) @ joint.child_offset
        return current, np.array(origins), np.array(axes)

    def ik(self, q0, left_target, right_target, tip_left=None, tip_right=None, preferred=None,
           iterations=800, damping=0.03, step=0.25, null_gain=0.02, margin=0.05):
        """Damped least squares with limit clamping. Returns q and final pose errors."""

        q = np.asarray(q0, dtype=float).copy()
        lower = np.array([joint.lower for joint in self.joints]) + margin
        upper = np.array([joint.upper for joint in self.joints]) - margin
        tip_left = np.eye(4) if tip_left is None else tip_left
        tip_right = np.eye(4) if tip_right is None else tip_right
        preferred = q0 if preferred is None else preferred
        errors = (np.inf, np.inf)
        for _ in range(iterations):
            rows, residual = [], []
            for chain, tip, target in ((self.left_chain, tip_left, left_target),
                                       (self.right_chain, tip_right, right_target)):
                pose, origins, axes = self.forward(q, chain)
                pose = pose @ tip
                jacobian = np.zeros((6, len(self.joints)))
                for position, index in enumerate(chain):
                    jacobian[:3, index] = np.cross(axes[position], pose[:3, 3] - origins[position])
                    jacobian[3:, index] = axes[position]
                rows.append(jacobian)
                residual.append(np.r_[target[:3, 3] - pose[:3, 3], rotation_error(target[:3, :3], pose[:3, :3])])
            J, e = np.vstack(rows), np.concatenate(residual)
            errors = (float(np.linalg.norm(np.r_[e[:3], e[6:9]])), float(np.linalg.norm(np.r_[e[3:6], e[9:]])))
            if errors[0] < 1e-4 and errors[1] < 1e-3:
                break
            inverse = J.T @ np.linalg.inv(J @ J.T + damping * damping * np.eye(12))
            move = inverse @ e + (np.eye(len(q)) - inverse @ J) @ (null_gain * (preferred - q))
            q = np.clip(q + step * move, lower, upper)
        return q, errors


def load_samples(height_dir: Path) -> list[dict]:
    text = (height_dir / "controller-samples.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]
