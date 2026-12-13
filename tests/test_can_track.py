"""Projected drink can, tray, occlusion and target switches."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from damascus.camera import Camera, Frame, base_projection
from damascus.pad_detector import project
from damascus.targets import Pick, Targets
from damascus.transfer import Transfer

FLOOR = -0.181
BASE = np.array([0.265, 0, FLOOR])
K = np.array([[685, 0, 640], [0, 685, 360], [0, 0, 1]])
T = np.eye(4)
T[:3, 3] = [BASE[0], 0.58, 0.40]
forward = BASE + [0, 0, 0.07] - T[:3, 3]
forward /= np.linalg.norm(forward)
right = np.array([-1, 0, 0])
T[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
PROJECTION = base_projection(T, K, 1280, 720)


def scene(offset=(0, 0, 0), height=0.15, flat=False):
    image = np.full((720, 1280, 3), 180, np.uint8)
    depth = np.zeros(image.shape[:2], np.float32)
    # No depth on the reflective lid. Two different wall colors and
    # scattered holes in the label must still yield a single selection.
    a, z = np.meshgrid(np.linspace(0.08, 3.06, 150), np.linspace(0, height, 230))
    y = np.full_like(a, 0.030) if flat else 0.030 * np.sin(a)
    surface = np.stack([0.030 * np.cos(a), y, z], axis=-1).reshape(-1, 3)
    uv, d = project(PROJECTION, surface + BASE + offset)
    order = d.argsort()[::-1]
    x, y = np.rint(uv[order]).astype(int).T
    depth[y, x] = d[order]
    image[y, x] = (195, 98, 30)
    image[365:] = 170
    depth[::7] = 0
    image[330:390, 795:855] = 20
    depth[330:390, 795:855] = 0.76
    return image, depth


def select(image, height=0.15):
    click, _ = project(PROJECTION, BASE + [0, 0.030, height / 2])
    tray = Pick.trace(
        image,
        [
            [x / 1280, y / 720]
            for x, y in [(795, 330), (854, 330), (854, 389), (795, 389)]
        ],
    )
    camera = Camera()
    camera.picks = (None, tray)
    camera.frame = Frame(
        time.perf_counter(), None, [], {}, image, True, picks=camera.picks
    )
    camera.pick("can", *(click / [1280, 720]).tolist())
    assert camera.picks[1] is tray
    return Targets(camera.picks)


def observe(targets, data, grip=None, raw=None):
    return targets.segment(*data, K, T, FLOOR, gripper=grip, raw_depth=raw)[1]


def test_upright_can_uses_live_side_without_silver_lid():
    data = scene()
    targets = select(data[0])
    cloud = observe(targets, data)
    assert cloud.shape == (2048, 3)
    assert targets.tracking == "visible" and targets.bottle is None
    assert targets.can.report()["diameterMm"] == pytest.approx(60, abs=2)
    assert targets.can.report()["heightMm"] == pytest.approx(150, abs=8)
    assert (
        np.max(abs(np.linalg.norm(cloud[:1024, :2] - BASE[:2], axis=1) - 0.03)) < 0.003
    )
    changed = Targets((targets.picks[0], None), previous=targets)
    assert changed.can is targets.can
    regular = Targets(
        (Pick.sample(data[0], 0.5, 0.5), targets.picks[1]), previous=targets
    )
    assert regular.can is None and regular.tray_depth is targets.tray_depth


@pytest.mark.parametrize("height,flat", [(0.045, False), (0.150, True)])
def test_short_cylinder_and_flat_surface_cannot_initialize_can(height, flat):
    data = scene(height=height, flat=flat)
    targets = select(data[0], height)
    assert observe(targets, data) is None
    assert targets.tracking == "missing" and targets.can.radius is None


def test_obstruction_cannot_replace_can_and_actual_lift_is_measured():
    image, depth = scene()
    targets = select(image)
    tcp = np.eye(4)
    tcp[:3, 3] = BASE + [0, 0.03, 0.075]
    assert observe(targets, (image, depth)) is not None
    assert observe(targets, (image, depth), (tcp, True)) is not None
    # A passing wrist has valid nearer depth but is excluded from observations.
    hidden, wrist = depth.copy(), depth.copy()
    hidden[:, 565:715] = 0
    wrist[:, 565:715] = 0.54
    assert observe(targets, (image, hidden), (tcp, True), wrist) is None
    assert targets.tracking == "covered"
    offset = np.array([0.022, 0.01, 0.041])
    tcp[:3, 3] += offset
    cloud = observe(targets, scene(offset), (tcp, True))
    assert targets.tracking == "visible"
    assert cloud[:1024, 2].min() > FLOOR + 0.04
    assert targets.can.pose[:2, 3] == pytest.approx((BASE + offset)[:2], abs=0.002)


def test_partial_side_does_not_redefine_geometry():
    image, depth = scene()
    targets = select(image)
    assert observe(targets, (image, depth)) is not None
    observed = targets.can.pose.copy()
    depth[:370, :700] = 0
    assert observe(targets, (image, depth)) is not None
    assert targets.tracking == "partial"
    np.testing.assert_array_equal(targets.can.pose, observed)


def test_can_is_not_a_bottle_motion_plan(monkeypatch):
    monkeypatch.setattr(
        "damascus.transfer.sensor_check",
        lambda _: SimpleNamespace(can={"wallPixels": 1000}),
    )
    with pytest.raises(ValueError, match="3D preview"):
        Transfer(SimpleNamespace(rig=None), None)
