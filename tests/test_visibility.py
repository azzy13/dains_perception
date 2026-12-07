"""Tests for groundingdino_ros.visibility.

640x360 @ 90 deg HFOV -> fx = fy = 320, so a 1 m object at depth d spans
320 / d pixels: hand-checkable. World is AirSim NED.
"""

import math
import types

import numpy as np
import pytest

from visibility import (Box, CameraPose, MinPixelArea, PinholeCamera,
                        is_target_visible, target_visibility, visible_targets)

CAM = PinholeCamera.from_fov(640, 360, 90.0)
NORTH = CameraPose(np.zeros(3))          # at origin, looking along +x (North)
CUBE = Box.cube(1.0)


def yawed(yaw_deg):
    """Camera at origin, yawed about the down axis (90 = looking East)."""
    h = math.radians(yaw_deg) / 2.0
    return CameraPose.from_quaternion((0, 0, 0), (math.cos(h), 0, 0, math.sin(h)))


def test_intrinsics_from_fov():
    assert CAM.fx == pytest.approx(320.0)
    assert (CAM.cx, CAM.cy) == (320.0, 180.0)


def test_dead_ahead_footprint_matches_hand_calc():
    r = target_visibility((10, 0, 0), CUBE, NORTH, CAM)
    assert r.visible and r.reason == "visible"
    assert r.depth == pytest.approx(10.0)
    # near face at 9.5 m dominates: 320 * 1.0 / 9.5
    assert r.footprint.w == pytest.approx(320 / 9.5)
    assert r.footprint.h == pytest.approx(320 / 9.5)
    # centred on the principal point
    assert (r.footprint.x0 + r.footprint.x1) / 2 == pytest.approx(320.0)


def test_ten_pixel_threshold_boundary():
    # near face at d - 0.5 spans 320 / (d - 0.5) px; 10 px at d = 32.5
    assert is_target_visible((32.0, 0, 0), CUBE, NORTH, CAM)        # 10.16 px
    r = target_visibility((33.5, 0, 0), CUBE, NORTH, CAM)           # 9.70 px
    assert not r.visible and r.reason == "too_small"


def test_threshold_is_per_axis():
    # a 4 m long, 0.2 m tall bar: wide but too short
    bar = Box(length=0.2, width=4.0, height=0.2)
    r = target_visibility((10, 0, 0), bar, NORTH, CAM)
    assert r.footprint.w > 10 and r.footprint.h < 10
    assert not r.visible
    # an area rule would accept it
    assert target_visibility((10, 0, 0), bar, NORTH, CAM, MinPixelArea(100)).visible


def test_behind_camera():
    r = target_visibility((-10, 0, 0), CUBE, NORTH, CAM)
    assert not r.visible and r.reason == "behind_camera"
    assert r.footprint is None


def test_outside_fov():
    # 63 deg off axis, beyond the 45 deg half-FOV
    r = target_visibility((10, 20, 0), CUBE, NORTH, CAM)
    assert not r.visible and r.reason == "out_of_frame"
    # level with the camera, beside it
    assert target_visibility((0, 10, 0), CUBE, NORTH, CAM).reason == "out_of_frame"


def test_partially_in_frame_counts_clipped_part():
    # 2 m cube centred on the right frustum edge (45 deg): left part in frame
    r = target_visibility((10, 10, 0), Box.cube(2.0), NORTH, CAM)
    assert r.visible
    assert r.footprint.x1 == pytest.approx(640.0)           # clipped at image edge
    assert r.footprint.x0 == pytest.approx(320 + 320 * 9 / 11)


def test_camera_inside_long_target_fills_frame():
    # truck straddling the camera: near-plane clipping, no sign flip
    truck = Box(length=10.0, width=3.0, height=3.0)
    r = target_visibility((0, 0, 0), truck, NORTH, CAM)
    assert r.visible
    assert (r.footprint.w, r.footprint.h) == (640.0, 360.0)


def test_camera_orientation_is_used():
    east = yawed(90)
    assert is_target_visible((0, 10, 0), CUBE, east, CAM)
    assert not is_target_visible((10, 0, 0), CUBE, east, CAM)


def test_vertical_offset_projects_up_in_image():
    # NED: z = -3 is 3 m above the camera, so it appears above centre (v < cy)
    r = target_visibility((10, 0, -3), CUBE, NORTH, CAM)
    assert r.visible and r.footprint.y1 < 180.0


def test_box_origin_bottom_sits_on_position():
    v = Box(4.5, 1.8, 1.5, origin="bottom").vertices(np.array([0.0, 0.0, 0.0]))
    assert v[:, 2].max() == pytest.approx(0.0)          # base at the ground
    assert v[:, 2].min() == pytest.approx(-1.5)         # roof 1.5 m up


def test_target_yaw_changes_footprint():
    car = Box(4.5, 1.8, 1.5)
    end_on = target_visibility((20, 0, 0), car, NORTH, CAM).footprint.w
    side_on = target_visibility((20, 0, 0), Box(4.5, 1.8, 1.5, yaw=math.pi / 2),
                                NORTH, CAM).footprint.w
    assert side_on > 2 * end_on


def test_body_and_mount_composition():
    # vehicle at origin facing East, camera mounted 1 m forward, pitched 90 deg down
    h = math.radians(90) / 2.0
    body = types.SimpleNamespace(
        position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
        orientation=types.SimpleNamespace(w=math.cos(h), x=0.0, y=0.0, z=math.sin(h)))
    pose = CameraPose.from_body_and_mount(body, mount_xyz=(1, 0, 0),
                                          mount_rpy_deg=(0, -90, 0))
    np.testing.assert_allclose(pose.position, [0, 1, 0], atol=1e-12)
    # 10 m straight below the camera is dead centre
    r = target_visibility((0, 1, 10), CUBE, pose, CAM)
    assert r.visible and r.depth == pytest.approx(10.0)
    assert (r.footprint.x0 + r.footprint.x1) / 2 == pytest.approx(320.0)
    assert (r.footprint.y0 + r.footprint.y1) / 2 == pytest.approx(180.0)


def test_accepts_airsim_value_objects():
    vec = types.SimpleNamespace(x_val=0.0, y_val=0.0, z_val=0.0)
    quat = types.SimpleNamespace(w_val=1.0, x_val=0.0, y_val=0.0, z_val=0.0)
    pose = CameraPose.from_pose(types.SimpleNamespace(position=vec, orientation=quat))
    tgt = types.SimpleNamespace(x_val=10.0, y_val=0.0, z_val=0.0)
    assert is_target_visible(tgt, CUBE, pose, CAM)


def test_visible_targets_by_id():
    out = visible_targets({
        "car_1": ((10, 0, 0), CUBE),
        "car_2": ((-10, 0, 0), CUBE),
        7: ((200, 0, 0), CUBE),
    }, NORTH, CAM)
    assert {k: v.reason for k, v in out.items()} == {
        "car_1": "visible", "car_2": "behind_camera", 7: "too_small"}
