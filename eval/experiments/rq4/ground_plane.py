"""Pixel <-> ground-plane geometry for a CARLA (Unreal) camera.

Unreal is left-handed: x forward, y right, z up; rotations are in degrees in
the order CARLA's ``Transform.get_matrix`` uses.  Image axes are u right,
v down, principal point at the image centre, square pixels, focal length from
the horizontal field of view.

This module is deliberately pose-in, metres-out and has no CARLA import, so the
same code serves the offline isolation harness (pose from gt.json) and a drone
(pose from GPS/IMU).  The ROS package's ``GroundProjector`` does the same thing
in AirSim's NED frame; the two should converge once RQ4 settles the method.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np


def rotation_ue(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """Camera-local (fwd, right, up) -> world, as CARLA's Transform.get_matrix."""
    p, y, r = (math.radians(a) for a in (pitch, yaw, roll))
    cp, sp, cy, sy, cr, sr = math.cos(p), math.sin(p), math.cos(y), math.sin(y), math.cos(r), math.sin(r)
    return np.array([
        [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
        [sp, -cp * sr, cp * cr],
    ])


class Camera:
    """A pinhole camera with a pose in Unreal world coordinates."""

    def __init__(self, pose: Dict[str, float], width: int, height: int):
        self.pos = np.array([pose["x"], pose["y"], pose["z"]], dtype=float)
        self.R = rotation_ue(pose["pitch"], pose["yaw"], pose.get("roll", 0.0))
        self.w, self.h = width, height
        self.f = width / (2.0 * math.tan(math.radians(pose["fov"]) / 2.0))
        self.cx, self.cy = width / 2.0, height / 2.0

    def world_to_pixel(self, p: np.ndarray) -> Optional[Tuple[float, float]]:
        loc = self.R.T @ (np.asarray(p, float) - self.pos)  # (fwd, right, up)
        if loc[0] <= 1e-6:
            return None
        return self.cx + self.f * loc[1] / loc[0], self.cy - self.f * loc[2] / loc[0]

    def pixel_to_plane(self, u: float, v: float, plane_z: float = 0.0) -> Optional[np.ndarray]:
        """Intersect the pixel's viewing ray with the horizontal plane z = plane_z."""
        d_local = np.array([1.0, (u - self.cx) / self.f, -(v - self.cy) / self.f])
        d = self.R @ d_local
        if abs(d[2]) < 1e-9:
            return None
        t = (plane_z - self.pos[2]) / d[2]
        if t <= 0:
            return None  # plane is behind the camera / above the horizon
        return self.pos + t * d


# Class half-heights (m) used to lift the box centre off the road: CARLA's
# Tesla Model 3 is ~1.49 m tall, its buses ~3.2-3.6 m.  Refined empirically by
# exp22 if the projection error says so.
HALF_HEIGHT = {"car": 0.75, "bus": 1.65}


def ground_point(cam: Camera, bbox_xywh, cls: str, method: str) -> Optional[np.ndarray]:
    """The vehicle's estimated ground position (x, y) from its image box.

    methods:
      bottom      bottom-centre of the box on z = 0 (the textbook contact point)
      centre      box centre on z = 0
      centre_h2   box centre on the plane at the class's half-height
    """
    x, y, w, h = bbox_xywh
    if method == "bottom":
        p = cam.pixel_to_plane(x + w / 2, y + h, 0.0)
    elif method == "centre":
        p = cam.pixel_to_plane(x + w / 2, y + h / 2, 0.0)
    elif method == "centre_h2":
        p = cam.pixel_to_plane(x + w / 2, y + h / 2, HALF_HEIGHT.get(cls, 0.75))
    else:
        raise ValueError(method)
    return None if p is None else p[:2]
