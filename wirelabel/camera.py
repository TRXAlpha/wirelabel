"""Pinhole camera on an aircraft: ENU world -> image pixels + range.

Conventions
- World: local ENU (metres).
- Attitude: aerospace ZYX Euler, yaw = heading from north (clockwise +),
  pitch = nose up +, roll = right wing down +. Body axes: x fwd, y right, z down.
- Camera axes (OpenCV): x right, y down, z forward (optical axis).
- Mount: extra yaw/pitch/roll of the camera relative to the body axes.
"""
from dataclasses import dataclass, field
import numpy as np


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_zyx(yaw_deg, pitch_deg, roll_deg):
    """Rotation taking body-frame vectors to the parent (NED) frame."""
    return _rz(np.radians(yaw_deg)) @ _ry(np.radians(pitch_deg)) @ _rx(np.radians(roll_deg))


ENU_TO_NED = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)
BODY_TO_CAM = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)  # cam = M @ body


@dataclass
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))  # k1 k2 p1 p2 k3

    @classmethod
    def from_hfov(cls, width, height, hfov_deg):
        f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
        return cls(width, height, f, f, (width - 1) / 2, (height - 1) / 2)


@dataclass
class Pose:
    position_enu: np.ndarray       # camera centre in ENU [m]
    yaw: float
    pitch: float
    roll: float
    mount_yaw: float = 0.0
    mount_pitch: float = 0.0
    mount_roll: float = 0.0

    def world_to_cam(self):
        r_body_to_ned = euler_zyx(self.yaw, self.pitch, self.roll)
        r_cam_to_body = euler_zyx(self.mount_yaw, self.mount_pitch, self.mount_roll)
        # cam vector = BODY_TO_CAM @ mount^T @ R_b2n^T @ ENU_TO_NED @ enu
        return BODY_TO_CAM @ r_cam_to_body.T @ r_body_to_ned.T @ ENU_TO_NED


class Camera:
    def __init__(self, K: Intrinsics, pose: Pose):
        self.K, self.pose = K, pose
        self.R = pose.world_to_cam()
        self.t = np.asarray(pose.position_enu, float)

    def to_cam(self, pts_enu):
        return (np.asarray(pts_enu, float) - self.t) @ self.R.T

    def project(self, pts_enu, near=1.0):
        """Return (uv[N,2], range[N], valid[N]). range = Euclidean distance."""
        pc = self.to_cam(pts_enu)
        z = pc[:, 2]
        valid = z > near
        zs = np.where(valid, z, 1.0)
        x, y = pc[:, 0] / zs, pc[:, 1] / zs
        k1, k2, p1, p2, k3 = self.K.dist
        if np.any(self.K.dist):
            r2 = x * x + y * y
            rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
            xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            x, y = xd, yd
        u = self.K.fx * x + self.K.cx
        v = self.K.fy * y + self.K.cy
        rng = np.linalg.norm(pc, axis=1)
        return np.column_stack([u, v]), rng, valid
