"""
Geometric visibility of simulator targets in a camera image.

Question answered: given a target's world position (as the sim reports it)
and the camera's world pose, does the target cover at least N x M pixels
of the image? Occlusion is ignored -- this is pure frustum + projected-size
geometry, intended as the ground-truth "target is visible" gate (e.g. the
denominator of the Prompt Coverage Ratio).

Conventions match geometry.py:
  world         AirSim NED (x=North, y=East, z=Down)
  camera body   x forward, y right, z down  (AirSim camera / vehicle axes)
  optical       x right, y down, z forward  (pinhole projection axes)

The pieces are deliberately separate so each can be swapped:

  PinholeCamera   intrinsics + image size        (from_fov for AirSim)
  CameraPose      camera position/rotation in world
                  (from_quaternion, from_body_and_mount, from_pose)
  TargetShape     anything that returns world-frame convex-hull vertices
                  (Box provided; add a class for other shapes)
  VisibilityCriterion  the pass/fail rule on the projected footprint
                  (MinPixelExtent(10, 10) by default)

Footprint method: take the shape's convex-hull vertices, clip that hull
against the camera's near plane, project the surviving vertices, take
their 2D bounding box and clip it to the image. For a convex shape this is
the exact bounding box of its silhouette within the image.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from geometry import rotation_from_quaternion, rotation_from_zyx

# camera body (x fwd, y right, z down) -> optical (x right, y down, z fwd)
_BODY_TO_OPTICAL = np.array([
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
])


# ----------------------------------------------------------------------
# Camera
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class PinholeCamera:
    """Pinhole intrinsics plus image size, in pixels."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    near: float = 0.05  # metres; points closer than this are not imaged

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float,
                 near: float = 0.05) -> "PinholeCamera":
        """AirSim style: horizontal FOV, square pixels, centred principal point."""

        if width <= 0 or height <= 0 or not (0.0 < hfov_deg < 180.0):
            raise ValueError(f"bad camera spec {width}x{height} @ {hfov_deg} deg")
        fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(width, height, fx, fx, width / 2.0, height / 2.0, near)

    def project(self, points_optical: np.ndarray) -> np.ndarray:
        """(N, 3) optical-frame points with z > 0 -> (N, 2) pixel coords."""

        z = points_optical[:, 2]
        u = self.fx * points_optical[:, 0] / z + self.cx
        v = self.fy * points_optical[:, 1] / z + self.cy
        return np.stack([u, v], axis=1)


def _xyz(obj) -> Tuple[float, float, float]:
    """Read a position from a ROS Point, an AirSim Vector3r, or a sequence."""

    if hasattr(obj, "x_val"):
        return float(obj.x_val), float(obj.y_val), float(obj.z_val)
    if hasattr(obj, "x"):
        return float(obj.x), float(obj.y), float(obj.z)
    x, y, z = obj
    return float(x), float(y), float(z)


def _wxyz(obj) -> Tuple[float, float, float, float]:
    """Read a quaternion from a ROS Quaternion, an AirSim Quaternionr, or (w,x,y,z)."""

    if hasattr(obj, "w_val"):
        return float(obj.w_val), float(obj.x_val), float(obj.y_val), float(obj.z_val)
    if hasattr(obj, "w"):
        return float(obj.w), float(obj.x), float(obj.y), float(obj.z)
    w, x, y, z = obj
    return float(w), float(x), float(y), float(z)


@dataclass(frozen=True)
class CameraPose:
    """Camera pose in world: position, and rotation camera-body -> world."""

    position: np.ndarray                     # (3,) world
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))  # (3,3)

    @classmethod
    def from_quaternion(cls, position, quaternion) -> "CameraPose":
        """Camera pose given directly, e.g. AirSim simGetCameraInfo().pose."""

        return cls(np.array(_xyz(position)),
                   rotation_from_quaternion(*_wxyz(quaternion)))

    @classmethod
    def from_pose(cls, pose) -> "CameraPose":
        """Any object with .position and .orientation (ROS or AirSim Pose)."""

        return cls.from_quaternion(pose.position, pose.orientation)

    @classmethod
    def from_body_and_mount(cls, body_pose, mount_xyz=(0.0, 0.0, 0.0),
                            mount_rpy_deg=(0.0, 0.0, 0.0)) -> "CameraPose":
        """Vehicle pose + camera mounting offset, as GroundProjector uses them."""

        body = cls.from_pose(body_pose)
        roll, pitch, yaw = (math.radians(v) for v in mount_rpy_deg)
        mount_rot = rotation_from_zyx(yaw, pitch, roll)
        position = body.position + body.rotation @ np.asarray(mount_xyz, float)
        return cls(position, body.rotation @ mount_rot)

    def world_to_optical(self, points_world: np.ndarray) -> np.ndarray:
        """(N, 3) world points -> (N, 3) optical-frame points."""

        body = (points_world - self.position) @ self.rotation  # R^T (X - p)
        return body @ _BODY_TO_OPTICAL.T


# ----------------------------------------------------------------------
# Target shapes
# ----------------------------------------------------------------------

class TargetShape(Protocol):
    """A convex target volume, placed by the sim-reported position."""

    def vertices(self, position: np.ndarray) -> np.ndarray:
        """(N, 3) world-frame vertices of the shape's convex hull."""
        ...


@dataclass(frozen=True)
class Box:
    """Oriented 3D box. length along heading, width across, height vertical.

    origin says where the sim-reported position sits on the box:
    "center" (geometric centre) or "bottom" (centre of the base -- typical
    for vehicle/pedestrian actor origins). In NED, "up" is -z.
    """

    length: float
    width: float
    height: float
    yaw: float = 0.0          # radians, about world down axis
    origin: str = "center"

    @classmethod
    def cube(cls, size: float, origin: str = "center") -> "Box":
        return cls(size, size, size, 0.0, origin)

    def vertices(self, position: np.ndarray) -> np.ndarray:
        hl, hw, hh = self.length / 2.0, self.width / 2.0, self.height / 2.0
        local = np.array([[sx * hl, sy * hw, sz * hh]
                          for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        if self.origin == "bottom":
            local[:, 2] -= hh  # lift box so its base is at the origin (NED up = -z)
        elif self.origin != "center":
            raise ValueError(f"unknown origin {self.origin!r}")
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return local @ rz.T + np.asarray(position, float)


# ----------------------------------------------------------------------
# Criterion and result
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class Footprint:
    """Projected target box clipped to the image, pixels (x0, y0, x1, y1)."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def h(self) -> float:
        return max(0.0, self.y1 - self.y0)


class VisibilityCriterion(Protocol):
    def __call__(self, footprint: Footprint) -> bool: ...


@dataclass(frozen=True)
class MinPixelExtent:
    """Visible if the in-image footprint is at least min_w x min_h pixels."""

    min_w: float = 10.0
    min_h: float = 10.0

    def __call__(self, footprint: Footprint) -> bool:
        return footprint.w >= self.min_w and footprint.h >= self.min_h


@dataclass(frozen=True)
class MinPixelArea:
    """Alternative rule: visible if the footprint box covers min_area pixels."""

    min_area: float = 100.0

    def __call__(self, footprint: Footprint) -> bool:
        return footprint.w * footprint.h >= self.min_area


@dataclass(frozen=True)
class Visibility:
    visible: bool
    reason: str                         # "visible", "behind_camera", "out_of_frame", "too_small"
    footprint: Optional[Footprint]      # clipped to the image; None if nothing projects
    depth: Optional[float]              # optical-frame z of the target position, metres


# ----------------------------------------------------------------------
# Core
# ----------------------------------------------------------------------

def _clip_to_near_plane(pts: np.ndarray, near: float) -> np.ndarray:
    """Vertices of (convex hull of pts) intersected with {z >= near}.

    Keeps the vertices in front, and adds the near-plane crossing of every
    front/behind vertex pair. The hull edges are among those pairs, so the
    result spans exactly the clipped hull; the extra crossings lie inside it.
    """

    front = pts[:, 2] >= near
    if front.all() or not front.any():
        return pts[front]
    a = pts[front][:, None, :]          # (F, 1, 3)
    b = pts[~front][None, :, :]         # (1, B, 3)
    t = (near - a[..., 2]) / (b[..., 2] - a[..., 2])
    crossings = (a + t[..., None] * (b - a)).reshape(-1, 3)
    return np.vstack([pts[front], crossings])


def target_visibility(
    target_position,
    shape: TargetShape,
    camera_pose: CameraPose,
    camera: PinholeCamera,
    criterion: VisibilityCriterion = MinPixelExtent(10.0, 10.0),
) -> Visibility:
    """Is the target visible in this camera, ignoring occlusion?"""

    position = np.array(_xyz(target_position))
    depth = float(camera_pose.world_to_optical(position[None])[0, 2])

    pts = camera_pose.world_to_optical(shape.vertices(position))
    pts = _clip_to_near_plane(pts, camera.near)
    if len(pts) == 0:
        return Visibility(False, "behind_camera", None, depth)

    uv = camera.project(pts)
    x0, y0 = uv.min(axis=0)
    x1, y1 = uv.max(axis=0)
    clipped = Footprint(max(x0, 0.0), max(y0, 0.0),
                        min(x1, float(camera.width)), min(y1, float(camera.height)))
    if clipped.w <= 0.0 or clipped.h <= 0.0:
        return Visibility(False, "out_of_frame", None, depth)

    ok = criterion(clipped)
    return Visibility(ok, "visible" if ok else "too_small", clipped, depth)


def is_target_visible(target_position, shape: TargetShape,
                      camera_pose: CameraPose, camera: PinholeCamera,
                      min_px: Tuple[float, float] = (10.0, 10.0)) -> bool:
    """Boolean shortcut: does the target paint at least min_px = (w, h) pixels?"""

    return target_visibility(target_position, shape, camera_pose, camera,
                             MinPixelExtent(*min_px)).visible


def visible_targets(
    targets: Mapping[object, Tuple[Sequence[float], TargetShape]],
    camera_pose: CameraPose,
    camera: PinholeCamera,
    criterion: VisibilityCriterion = MinPixelExtent(10.0, 10.0),
) -> Dict[object, Visibility]:
    """Per-id visibility for every target the sim reports: {id: (position, shape)}."""

    return {tid: target_visibility(pos, shp, camera_pose, camera, criterion)
            for tid, (pos, shp) in targets.items()}
