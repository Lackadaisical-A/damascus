"""Phone calibration uses the table around the display, even at an edge."""

from base64 import b64decode
import lzma
from pathlib import Path

import cv2
import numpy as np
import pytest

from damascus import workspace
from damascus.camera import (
    DETECT,
    DICT,
    check_table,
    register,
    segment,
    base_projection,
    phone_border,
)
from damascus.plane import refine_plane
from damascus.workspace import Workspace

TARGETS = Path(__file__).resolve().parents[1] / "output/phone"


def test_small_phone_border_uses_the_full_edge_and_rejects_low_contrast():
    image = np.full((70, 90), 255, np.uint8)
    image[20:41, 27:66] = 0
    image = cv2.GaussianBlur(image, (5, 5), 0.65)
    true = np.array([[26.5, 19.5], [65.5, 19.5], [65.5, 40.5], [26.5, 40.5]])
    guess = np.array([[27.0, 20.0], [65.0, 19.0], [65.0, 40.0], [26.0, 41.0]])
    corrected = phone_border(image, guess)
    np.testing.assert_allclose(corrected, true, atol=0.18)
    np.testing.assert_array_equal(phone_border(np.zeros_like(image), guess), guess)
    np.testing.assert_array_equal(phone_border(image, guess * 0.3), guess * 0.3)


def test_qr_contains_only_the_standalone_marker_page():
    qr = cv2.imread(str(TARGETS / "PAUL-scan.png"), cv2.IMREAD_GRAYSCALE)
    decoded = cv2.QRCodeDetector().detectAndDecode(qr)[0]
    assert decoded == (TARGETS / "PAUL-phone.url.txt").read_text().strip()
    address, payload = decoded.split("#PAUL/")
    assert address == "https://itty.bitty.site/"
    html = lzma.decompress(b64decode(payload), format=lzma.FORMAT_ALONE)
    assert html.decode() == (TARGETS / "PAUL-phone.html").read_text()
    assert b"<script" not in html and b"http" not in html and b"127.0.0.1" not in html
    assert b'viewBox="-1 -1 8 8"' in html
    target = cv2.imread(str(TARGETS / "PAUL-marker.png"), cv2.IMREAD_GRAYSCALE)
    corners, ids, _ = DETECT.detectMarkers(target)
    assert ids.tolist() == [[0]]
    np.testing.assert_allclose(
        np.ptp(corners[0][0], axis=0) + 1, np.array(target.shape) * 0.75
    )


def test_phone_geometry_roundtrip_and_validation(monkeypatch, tmp_path):
    monkeypatch.setattr(workspace, "FILE", tmp_path / "workspace.json")
    phone = Workspace(184.15, 70, 165, 40, 48.45, 7.4, -42)
    phone.save()
    assert Workspace.load() == phone
    for angle in (181, -184, float("nan"), True):
        with pytest.raises(ValueError):
            Workspace(yaw=angle)
    assert phone.z == pytest.approx(-0.18655)
    assert phone.origin == pytest.approx((0.1088353, -0.125, -0.17915))
    for width, height in [
        (0, 8),
        (48, 0),
        (True, 9),
        (49, -1),
        (80, 51),
        (48, None),
        ("48", 9),
        (121, 10),
        (float("inf"), 10),
        (48, float("nan")),
    ]:
        with pytest.raises(ValueError):
            Workspace(marker_mm=width, screen_mm=height)


def test_paper_size_is_explicit_and_phone_height_cannot_be_lost():
    assert Workspace(marker_mm=75, source="paper").screen_mm == 0
    for source, rise in [("phone", 0), ("paper", 7.4), ("other", 0)]:
        with pytest.raises(ValueError):
            Workspace(marker_mm=75, screen_mm=rise, source=source)


def test_scaled_print_gives_size_hint_without_accepting_wrong_settings():
    k = np.array([[640.0, 0, 320], [0, 640.0, 240], [0, 0, 1.0]])
    image = np.full((480, 640, 3), 255, np.uint8)
    image[210:271, 290:351] = cv2.aruco.generateImageMarker(DICT, 0, 61)[:, :, None]
    depth = np.full(image.shape[:2], 0.8, dtype="f")
    paper = Workspace(marker_mm=75, source="paper")
    phone = Workspace(marker_mm=48.45, screen_mm=7.4)
    with pytest.raises(ValueError, match=r"Marker seen.*about 75 mm.*80 mm"):
        check_table(image, k, depth, Workspace())
    with pytest.raises(ValueError, match=r"Marker seen.*48.45 mm"):
        check_table(image, k, depth, phone)
    pose, rms = check_table(image, k, depth, paper)
    assert rms < 0.1
    assert pose[2, 3] == pytest.approx(0.8 + paper.z, abs=0.001)
    # Glass alone cannot produce a width hint or validate the desk.
    depth[:] = 0
    depth[210:271, 290:351] = 0.8
    with pytest.raises(ValueError, match="Clear the table"):
        check_table(image, k, depth, phone)
    image[210:271, 90:151] = image[210:271, 290:351]
    with pytest.raises(ValueError, match="Multiple markers"):
        check_table(image, k, depth, paper)


@pytest.mark.parametrize("tilt", [0.0, 0.55, 1.0])
def test_iphone_at_table_edge_with_no_screen_depth(tilt):
    ws = Workspace(184.15, 70, 165, 40, 48.45, 7.4)
    k = np.array([[950.0, 0, 640], [0, 950.0, 360], [0, 0, 1.0]])
    center = np.array([0.0, 0.0, 0.600])
    rvec = np.array([np.pi - tilt, 0.0, 0.0])
    rotation = cv2.Rodrigues(rvec)[0]
    normal = rotation[:, 2]
    corners = (
        np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]) * ws.marker_mm / 2000
    )
    pixels = cv2.projectPoints(corners, rvec, center, k, None)[0].reshape(4, 2)
    mapping = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [299, 0], [299, 299], [0, 299]]), pixels.astype("f")
    )
    marker = cv2.aruco.generateImageMarker(DICT, 0, 300)
    gray = cv2.warpPerspective(marker, mapping, (1280, 720), borderValue=255)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    y, x = np.mgrid[:720, :1280]
    rays = np.stack(((x - 640) / 950, (y - 360) / 950, np.ones_like(x)), axis=-1)
    depth = (normal @ center - ws.screen_mm / 1000) / (rays @ normal)
    table = (rays * depth[:, :, None] - center) @ rotation
    # The camera bump overhangs the edge. Remove all data beyond that edge,
    # under the handset and in periodically missing depth scanlines.
    depth[table[:, :, 1] > 0.045] = 0
    depth[(abs(table[:, :, 0]) < 0.041) & (abs(table[:, :, 1]) < 0.087)] = 0
    depth[::5] = 0
    assert register(image, k, depth, Workspace()) is None
    raw = register(image, k, depth, ws)
    assert raw is not None
    pose, rms = refine_plane(raw, depth, k, ws)
    from dataclasses import replace

    rotated, _ = refine_plane(raw, depth, k, replace(ws, yaw=90))
    np.testing.assert_allclose(
        rotated[:3, :3],
        np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) @ pose[:3, :3],
        atol=1e-9,
    )
    geom = base_projection(rotated, k, 1280, 720)
    ray = np.array(geom["rays"]) @ [0.5, 0.5, 1]
    np.testing.assert_allclose(geom["eye"] + ray * 0.6, ws.origin, atol=0.001)
    assert rms < 0.1
    np.testing.assert_allclose(
        pose[:3, :3] @ center + pose[:3, 3], ws.origin, atol=0.001
    )
    np.testing.assert_allclose(
        pose[:3, :3] @ (center - normal * 0.0074) + pose[:3, 3],
        [*ws.origin[:2], ws.z],
        atol=0.001,
    )
    # Returns from the phone alone must never register the table.
    shiny = np.zeros_like(depth)
    shiny[240:480, 585:695] = 0.60
    with pytest.raises(ValueError, match="phone"):
        refine_plane(raw, shiny, k, ws)
    wrong = Workspace(184.15, 70, 165, 40, 80, 7.4)
    with pytest.raises(ValueError, match="phone"):
        refine_plane(register(image, k, depth, wrong), depth, k, wrong)
    if not tilt:
        # Low objects remain visible even when their tops are below the glass.
        image[410:455, 725:775] = (0, 110, 255)
        image[455:520, 785:850] = (255, 230, 0)
        depth[410:520, 725:850] = 0.6014
        _, cloud, labels = segment(image, depth, k, pose, (13, 93), ws)
        assert labels == ["Block", "Tray"]
        np.testing.assert_allclose(cloud[:, 2], ws.z + 0.006, atol=0.0001)
