"""Forward kinematics and camera-frame Jacobian of a serial chain read from URDF."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np


def skew(p: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -p[2], p[1]], [p[2], 0.0, -p[0]], [-p[1], p[0], 0.0]])


def rot_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF convention: fixed-axis roll, pitch, yaw."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    K = skew(axis)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def inv_se3(T: np.ndarray) -> np.ndarray:
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def rotation_angle(R: np.ndarray) -> float:
    """Geodesic angle of a rotation matrix [rad], accurate near zero."""
    s = 0.5 * np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    c = 0.5 * (np.trace(R) - 1.0)
    return float(np.arctan2(s, c))


@dataclass
class _Joint:
    name: str
    T: np.ndarray  # fixed transform parent link -> joint frame
    axis: np.ndarray | None  # None for a fixed joint
    lower: float = -np.inf
    upper: float = np.inf


class SerialChain:
    """Kinematics from ``base`` to ``tip``, e.g. the camera optical frame."""

    def __init__(self, joints: list[_Joint]):
        self._joints = joints
        moving = [j for j in joints if j.axis is not None]
        self.joint_names = [j.name for j in moving]
        self.lower = np.array([j.lower for j in moving])
        self.upper = np.array([j.upper for j in moving])
        self.n = len(moving)

    @classmethod
    def from_urdf(cls, urdf: str, base: str, tip: str) -> "SerialChain":
        by_child = {j.find("child").get("link"): j for j in ET.fromstring(urdf).findall("joint")}
        chain, link = [], tip
        while link != base:
            if link not in by_child:
                raise ValueError(f"no joint path from '{base}' to '{tip}' (stopped at '{link}')")
            el = by_child[link]
            T = np.eye(4)
            origin = el.find("origin")
            if origin is not None:
                T[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
                T[:3, :3] = rot_rpy(*[float(v) for v in origin.get("rpy", "0 0 0").split()])
            joint = _Joint(el.get("name"), T, None)
            if el.get("type") in ("revolute", "continuous"):
                axis_el = el.find("axis")
                axis = np.array([float(v) for v in axis_el.get("xyz").split()]
                                if axis_el is not None else [1.0, 0.0, 0.0])
                joint.axis = axis / np.linalg.norm(axis)
                limit = el.find("limit")
                if el.get("type") == "revolute" and limit is not None:
                    joint.lower = float(limit.get("lower"))
                    joint.upper = float(limit.get("upper"))
            elif el.get("type") != "fixed":
                raise ValueError(f"unsupported joint type '{el.get('type')}'")
            chain.append(joint)
            link = el.find("parent").get("link")
        return cls(chain[::-1])

    def with_tip_offset(self, T: np.ndarray) -> "SerialChain":
        """Copy of the chain with an extra fixed transform at the tip."""
        return SerialChain(self._joints + [_Joint("tip_offset", np.asarray(T, float), None)])

    def _walk(self, q):
        """Yield the tip pose and the world axis/origin of every moving joint."""
        T, axes, origins, i = np.eye(4), [], [], 0
        for joint in self._joints:
            T = T @ joint.T
            if joint.axis is not None:
                axes.append(T[:3, :3] @ joint.axis)
                origins.append(T[:3, 3].copy())
                R = np.eye(4)
                R[:3, :3] = rot_axis(joint.axis, q[i])
                T = T @ R
                i += 1
        return T, np.array(axes), np.array(origins)

    def fk(self, q) -> np.ndarray:
        """Pose of the tip in the base frame (4x4)."""
        return self._walk(q)[0]

    def jacobian(self, q) -> np.ndarray:
        """6xn Jacobian: tip twist (v, w), expressed in the *tip* frame.

        This is the product cVe * eJe of the visual-servoing literature, with the
        hand-eye transform already folded into the chain.
        """
        T, axes, origins = self._walk(q)
        Jv = np.cross(axes, T[:3, 3] - origins)
        Rt = T[:3, :3].T
        return np.vstack([Rt @ Jv.T, Rt @ axes.T])
