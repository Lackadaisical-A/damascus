import cv2
import numpy as np
import pytest

from damascus.camera import DICT, draw_reference, register, segment
from damascus.session import table_points
from damascus.policy import HOME, Observation, batch, preview, tool
from damascus.simulation import observe


def test_overhead_marker_and_objects(monkeypatch):
    monkeypatch.delenv("BASE_HEIGHT_MM", raising=False)
    for axis in "XYZ":
        monkeypatch.delenv("MARKER_" + axis, raising=False)
    k = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    image = np.full((480, 640, 3), 255, np.uint8)
    depth = np.full((480, 640), 0.50, "f")
    assert register(image, k, depth) is None
    image[200:281, 280:361] = cv2.aruco.generateImageMarker(DICT, 0, 81)[:, :, None]
    assert register(image, k, depth + 0.1) is None
    transform = register(image, k, depth)
    np.testing.assert_allclose(transform[:3, 3], [0.0388353, -0.15, 0.4976], atol=0.001)
    np.testing.assert_allclose(transform[:3, :3], np.diag([1, -1, -1]), atol=0.001)
    overlay = np.zeros_like(image)
    draw_reference(overlay, k, transform)
    assert overlay[68, 320].any()
    image[112:147, 440:472] = (0, 110, 255)
    image[10:90, 407:501] = (255, 230, 0)
    depth[:150] = 0.48
    _, cloud, labels = segment(image, depth, k, transform, (13, 93))
    assert labels == ["Block", "Tray"]
    assert cloud.shape == (2048, 3)
    np.testing.assert_allclose(cloud[:, 2], 0.0176, atol=0.001)
    block, tray = table_points(cloud, False)
    assert len(block) == len(tray) == 768
    assert set(block[2::3]) == {18}
    depth[:100] = 0
    assert segment(image, depth, k, transform, (13, 93))[1] is None


def test_oblique_view(monkeypatch):
    monkeypatch.delenv("BASE_HEIGHT_MM", raising=False)
    for axis in "XYZ":
        monkeypatch.delenv("MARKER_" + axis, raising=False)
    k = np.array([[950.0, 0, 640], [0, 950.0, 360], [0, 0, 1.0]])
    corners = np.array(
        [[-0.04, 0.04, 0], [0.04, 0.04, 0], [0.04, -0.04, 0], [-0.04, -0.04, 0]]
    )
    rotation = np.array([np.pi - 0.65, 0.0, 0.0])
    translation = np.array([0.04, -0.075, 0.6])
    pixels = cv2.projectPoints(corners, rotation, translation, k, None)[0].reshape(4, 2)
    marker = cv2.aruco.generateImageMarker(DICT, 0, 300)
    mapping = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [299, 0], [299, 299], [0, 299]]), pixels.astype("f")
    )
    gray = cv2.warpPerspective(marker, mapping, (1280, 720), borderValue=255)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    transform = register(image, k, np.full_like(gray, 0.6, dtype="f"))
    assert transform is not None
    np.testing.assert_allclose(
        transform[:3, :3], cv2.Rodrigues(rotation)[0].T, atol=0.02
    )
    center = transform[:3, :3] @ translation + transform[:3, 3]
    np.testing.assert_allclose(center, [0.0388353, -0.15, -0.0024], atol=0.008)


def test_geometry_and_timing():
    demo = [observe(i / 10) for i in range(96)]
    data = batch(demo, demo[0])
    assert data["clouds"].shape == (96, 2048, 3)
    assert set(data["grips"]) == {0, 1}
    assert data["start"].shape == (4, 4)
    with pytest.raises(ValueError, match="Interrupted"):
        batch(demo[:6] + demo[30:], demo[0])
    with pytest.raises(ValueError):
        Observation(HOME, np.full((2048, 3), np.nan), True, 0)


def test_unreachable_target_keeps_pose_and_grip():
    start = tool(HOME)
    far = start.copy()
    far[0, 3] += 1
    a, b = preview(HOME, dict(targets=[start, far], grips=[1, 0]))["frames"]
    assert a["reachable"] and not b["reachable"]
    assert b["pose"] == a["pose"]
    assert b["mm"] > 100
