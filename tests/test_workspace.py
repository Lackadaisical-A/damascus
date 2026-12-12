"""No USB, motor, or camera access required."""

from types import SimpleNamespace
from unittest.mock import Mock
import time

import cv2
import numpy as np
import pytest

from damascus import workspace, rig, voice
from damascus.camera import Camera, DICT, Frame, register, segment
from damascus.plane import Tracker, refine_plane
from damascus.session import Session
from damascus.simulation import layout, observe, reachability
from damascus.workspace import Workspace

DROP = 184.15


def test_parked_rail_displacement_keeps_table_marker_fixed(monkeypatch, tmp_path):
    monkeypatch.setattr(workspace, "FILE", tmp_path / "workspace.json")
    workspace.FILE.write_text('{"height":184.15,"forward":80,"right":150}')
    home = Workspace.load()
    assert home.travel == 0
    for travel in (40, -40, 150, 215):
        parked = Workspace(DROP, home.forward, home.right, travel)
        parked.save()
        assert Workspace.load() == parked
        assert parked.origin[1] == pytest.approx((travel - 150) / 1000)
        np.testing.assert_allclose(
            np.array(parked.origin) + [0, -travel / 1000, 0], home.origin
        )
    for travel in (float("nan"), True, 1001, -905):
        with pytest.raises(ValueError):
            Workspace(DROP, 80, 150, travel)


def test_measurement_and_local_override(monkeypatch, tmp_path):
    monkeypatch.setattr(workspace, "FILE", tmp_path / "settings.json")
    monkeypatch.setenv("BASE_HEIGHT_MM", "184.15")
    monkeypatch.setenv("MARKER_Z", "-0.05")
    monkeypatch.delenv("MARKER_X", raising=False)
    monkeypatch.delenv("MARKER_Y", raising=False)
    ws = Workspace.load()
    assert ws.height == pytest.approx(7.25 * 25.4)
    assert ws.origin == pytest.approx((0.0388353, -0.150, -0.18655))
    monkeypatch.delenv("BASE_HEIGHT_MM")
    assert Workspace.load().z == pytest.approx(-0.05)
    updated = Workspace(DROP, 108, -92)
    updated.save()
    assert Workspace.load().origin == pytest.approx((0.1468353, 0.092, -0.18655))
    for bad in [None, True, "123", float("nan"), float("inf"), 800]:
        with pytest.raises(ValueError):
            Workspace(bad)


def test_raised_marker_and_object_cloud():
    ws = Workspace(DROP, 70, 165, 40)
    k = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    image = np.full((480, 640, 3), 255, np.uint8)
    depth = np.full((480, 640), 0.5, "f")
    marker = cv2.aruco.generateImageMarker(DICT, 0, 81)[:, :, None]
    image[200:281, 280:361] = marker
    image[200:281, 80:161] = marker
    assert register(image, k, depth, ws) is None
    image[200:281, 80:161] = 255
    raw = register(image, k, depth, ws)
    pose, rms = refine_plane(raw, depth, k, ws)
    assert rms < 0.01
    np.testing.assert_allclose(pose[:3, 3], [0.1088353, -0.125, 0.31345], atol=0.001)
    image[112:147, 440:472] = (0, 110, 255)
    image[10:90, 407:501] = (255, 230, 0)
    assert segment(image, depth, k, pose, (13, 93), ws)[1] is None
    depth[:150] = 0.48
    _, cloud, labels = segment(image, depth, k, pose, (13, 93), ws)
    assert labels == ["Block", "Tray"]
    assert cloud.shape == (2048, 3)
    np.testing.assert_allclose(cloud[:, 2], -0.16655, atol=0.0001)


def test_oblique_plane_with_missing_depth_and_clutter():
    ws = Workspace(DROP)
    k = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    true = cv2.Rodrigues(np.array([np.pi - 0.5, 0, 0]))[0]
    n = true[:, 2]
    center = np.array([0.04, -0.075, 0.60])
    y, x = np.mgrid[:480, :640]
    rays = np.stack(((x - 320) / 500, (y - 240) / 500, np.ones_like(x)), axis=-1)
    depth = n.dot(center) / (rays @ n)
    depth[::5] = 0
    depth[150:175, 320:350] -= 0.024
    initial = np.eye(4)
    initial[:3, :3] = cv2.Rodrigues(np.array([np.pi - 0.47, 0, 0]))[0].T
    initial[:3, 3] = ws.origin - initial[:3, :3] @ (center * 1.01)
    pose, rms = refine_plane(initial, depth, k, ws)
    assert rms < 0.1
    np.testing.assert_allclose(pose[:3, :3], true.T, atol=0.0001)
    np.testing.assert_allclose(
        pose[:3, :3] @ center + pose[:3, 3], ws.origin, atol=0.0001
    )
    with pytest.raises(ValueError, match="more depth"):
        refine_plane(initial, np.zeros_like(depth), k, ws)


def test_alignment_requires_stability_and_expires():
    t = Tracker()
    pose = np.eye(4)
    for stamp in (1, 1.3):
        t.update(stamp, pose, 1.5)
        assert t.pose is None
    t.update(1.6, pose, 1.5)
    assert t.pose is pose
    t.update(1.9)
    assert t.pose is pose
    t.update(2.7)
    assert t.pose is None and t.rms is None
    for stamp in (3, 3.3, 3.6):
        t.update(stamp, pose, 1)
    moved = pose.copy()
    moved[0, 3] += 0.1
    t.update(4, moved, 1)
    assert t.pose is None


def test_raised_simulation_reaches_targets_at_actual_height():
    _, block, tray, floor = layout(DROP)
    assert floor == pytest.approx(Workspace(DROP).z)
    assert block[2] == pytest.approx(floor + 0.018, abs=0.0001)
    assert tray[2] == pytest.approx(floor + 0.026, abs=0.0001)
    assert reachability(np.stack([block, tray])) == [True, True]
    assert observe(0, DROP).cloud[:, 2].min() == pytest.approx(floor, abs=0.0001)


def test_saved_marker_profiles_survive_reload_without_moving_arm(monkeypatch, tmp_path):
    monkeypatch.setattr(workspace, "FILE", tmp_path / "settings.json")
    monkeypatch.setattr(voice, "key", lambda: None)
    workspace.FILE.write_text(
        '{"height":184.15,"forward":61,"right":344,"marker_mm":48.45,"screen_mm":7.4,"yaw":176}'
    )
    phone = Workspace.load()
    device = Mock(camera=Camera(), frame=None, model=SimpleNamespace(mounts=None))
    s = Session(device, Mock(ready=True), Mock(enabled=False))
    try:
        assert s.alternate is None and phone.source == "phone"
        s.command(
            "workspace",
            height=DROP,
            forward=27,
            right=-92,
            marker_mm=75,
            screen_mm=0,
            source="paper",
            yaw=17,
        )
        assert s.workspace.source == "paper"
        assert s.view()["alternateWorkspace"]["marker_mm"] == 48.45
        s.command("workspace", **{**s.view()["workspace"], "forward": 83})
        assert s.workspace.forward == 83 and s.alternate == phone
        assert Workspace.load_pair() == (s.workspace, phone)
        paper = s.workspace
    finally:
        s.close()
    restored = Session(device, Mock(ready=True), Mock(enabled=False))
    try:
        restored.command("workspace", **restored.view()["alternateWorkspace"])
        assert Workspace.load_pair() == (phone, paper)
        assert restored.workspace == phone
        assert device.camera.request[1] == phone
        device.connect.assert_not_called()
        device.align.assert_not_called()
    finally:
        restored.close()


def test_mode_switch_invalidates_take_without_arming(monkeypatch, tmp_path):
    monkeypatch.setattr(workspace, "FILE", tmp_path / "settings.json")
    monkeypatch.setattr(voice, "key", lambda: None)
    device = Mock(camera=Camera(), frame=None, model=SimpleNamespace(mounts=None))
    device.poll.return_value = None
    device.reset_detected = False
    device.missing.return_value = []
    monkeypatch.setattr(rig, "Rig", Mock(return_value=device))
    s = Session(None, Mock(ready=True), Mock(enabled=False))
    try:
        s.command("prepare")
        s.tick(s.now + 2)
        s.command("confirm")
        s.command("mode", target="hardware")
        assert s.sim and not s.view()["changeable"]
        device.start.assert_not_called()
        s.command("stop")
        s.samples.append(observe(0))
        s.command("mode", target="hardware")
        device.start.assert_called_once()
        device.connect.assert_not_called()
        assert not s.sim and s.phase == "idle" and not s.samples
        stale = Frame(
            time.perf_counter(),
            None,
            [],
            {},
            None,
            True,
            generation=device.camera.request[0],
        )
        device.frame = device.camera.frame = stale
        s.command("workspace", height=DROP, forward=118, right=-30, travel=25)
        assert Workspace.load() == Workspace(DROP, 118, -30, 25)
        assert device.frame is None and device.camera.current() is None
        s.command(
            "workspace",
            height=DROP,
            forward=118,
            right=-30,
            travel=25,
            marker_mm=48.45,
            screen_mm=7.4,
        )
        assert Workspace.load() == Workspace(DROP, 118, -30, 25, 48.45, 7.4)
        assert s.view()["workspace"]["screen_mm"] == 7.4 and s.phase == "idle"
        device.connect.assert_not_called()
        s.command(
            "workspace", height=DROP, forward=118, right=-30, marker_mm=80, screen_mm=0
        )
        assert Workspace.load() == Workspace(DROP, 118, -30, 25)
        device.camera.frame = stale
        assert device.camera.current() is None
        s.command("workspace", height=None, forward=118, right=-30)
        assert s.notice and s.workspace.height == DROP
        s.command("prepare")
        s.tick(s.now + 2)
        s.command("confirm")
        assert s.authorized
        s.command("workspace", height=1, forward=0, right=0, travel=0)
        s.command("mode", target="simulation")
        assert s.workspace.height == DROP and s.workspace.travel == 25 and not s.sim
        s.command("stop")
        s.command("mode", target="simulation")
        s.releasing.result(timeout=2)
        s.tick(s.now + 0.2)
        assert s.sim and s.phase == "idle" and s.view()["changeable"]
        assert s.view()["floor"] == pytest.approx(-0.18655)
        device.close.assert_called_once()
        device.align.assert_not_called()
    finally:
        s.close()
