import time
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest

from damascus.camera import Camera, Frame
from damascus.targets import Pick, Targets
from damascus.rig import Rig
from damascus.session import Session
from damascus.workspace import Workspace


K = np.array([[500.0, 0, 160], [0, 500.0, 120], [0, 0, 1.0]])
POSE = np.diag([1.0, -1.0, -1.0, 1.0])
POSE[2, 3] = 0.5
TABLE = Workspace()


def scene(x=55, hidden=False, missing=False):
    img = np.full((240, 320, 3), 190, np.uint8)
    depth = np.full((240, 320), 0.5, "f")
    # A larger dark distractor, a black tray, and a black block
    for roi, z in ((np.s_[12:70, 12:120], 0.41), (np.s_[90:170, 174:290], 0.48)):
        img[roi] = 18
        depth[roi] = z
    if not hidden:
        roi = np.s_[112:144, x : x + 32]
        img[roi] = (13, 15, 17)
        depth[roi] = 0.445 if not missing else 0
    return img, depth


def select(x, y=124):
    return Pick.sample(scene()[0], x / 320, y / 240)


def detect(targets, **kwargs):
    return targets.segment(*scene(**kwargs), K, POSE, TABLE.z)


def box(x, y, w, h):
    return [
        [i / 320, j / 240] for i, j in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
    ]


def test_outline_ignores_hue_and_follows_a_block_onto_a_dark_tray():
    img, _ = scene()
    block = Pick.trace(img, box(55, 112, 31, 31))
    tray = Pick.trace(img, box(174, 90, 115, 79))
    targets = Targets((block, tray))
    for x in range(55, 222, 6):
        _, cloud, labels = detect(targets, x=x)
        assert labels == ["Block", "Tray"], targets.issues
        np.testing.assert_allclose(cloud[:1024, 2], 0.055, atol=1e-6)
        np.testing.assert_allclose(cloud[1024:, 2], 0.02, atol=1e-6)
        assert cloud[:1024, 0].mean() == pytest.approx(
            (x + 15.5 - 160) * 0.445 / 500, abs=0.001
        )
    assert detect(targets, hidden=True)[1] is None
    assert detect(Targets((block, block)))[1] is None
    assert detect(Targets((select(68), tray)))[1] is not None
    assert detect(Targets((block, select(213))))[1] is not None


def test_outline_never_fills_missing_depth_or_uses_a_thin_fringe():
    img, depth = scene(missing=True)
    targets = Targets((Pick.trace(img, box(55, 112, 31, 31)), select(213)))
    depth[113:116, 55:87] = 0.445
    assert targets.segment(img, depth, K, POSE, TABLE.z)[1] is None
    assert "depth" in targets.issues["Block"]
    assert detect(targets)[1] is not None
    assert detect(targets, missing=True)[1] is None
    for outline in (
        [],
        [[0, 0], [0, 1]],
        [[0.2, 0.2]] * 4,
        [[0.1, 0.1]] * 121,
        [[1, 0]] * 3,
        [[-1, 0.5]] * 3,
        [[None, 0]] * 3,
        [True] * 3,
    ):
        with pytest.raises(ValueError):
            Pick.trace(img, outline)


def test_same_color_block_can_move_into_tray_with_live_depth():
    targets = Targets((select(68), select(213)))
    for x in range(55, 222, 12):
        _, cloud, labels = detect(targets, x=x)
        assert labels == ["Block", "Tray"]
        assert cloud.shape == (2048, 3)
        np.testing.assert_allclose(cloud[:1024, 2], 0.055, atol=1e-6)
        np.testing.assert_allclose(cloud[1024:, 2], 0.020, atol=1e-6)
        assert cloud[:1024, 0].mean() == pytest.approx(
            (x + 15.5 - 160) * 0.445 / 500, abs=0.001
        )
    _, cloud, labels = detect(targets, hidden=True)
    assert labels == ["Tray"] and cloud is None
    assert "Lost" in targets.issues["Block"]


def test_missing_or_duplicate_selections_never_supply_two_clouds():
    for picks in ((select(68), None), (None, select(214)), (select(214), select(209))):
        targets = Targets(picks)
        for _ in range(2):
            _, cloud, labels = detect(targets)
            assert len(labels) == 1 and cloud is None
    targets = Targets((select(68), select(214)))
    _, cloud, labels = detect(targets, missing=True)
    assert labels == ["Tray"] and cloud is None
    assert "depth" in targets.issues["Block"]
    assert detect(targets)[1] is not None
    img, dep = scene()
    dep[:, 174:] = 0
    assert targets.segment(img, dep, K, POSE, TABLE.z)[1] is None
    assert targets.segment(img, dep, K, None, TABLE.z)[1] is None


def test_click_while_preparing_rechecks_without_authorizing_motion(
    monkeypatch, tmp_path
):
    from damascus import workspace, voice

    monkeypatch.setattr(workspace, "FILE", tmp_path / "workspace.json")
    monkeypatch.setattr(voice, "key", lambda: None)
    cam = Camera()
    rig = Mock(camera=cam, model=SimpleNamespace(mounts=None))
    s = Session(rig, Mock(ready=True), Mock(enabled=False))
    try:
        s.command("prepare")
        f = Frame(
            time.perf_counter(),
            None,
            [],
            {},
            scene()[0],
            True,
            generation=cam.request[0],
        )
        rig.frame = cam.frame = f
        s.command("pick", target="block", x=-0.1, y=0.5)
        assert s.phase == "preparing" and s.notice and cam.current() is f
        s.command("pick", target="block", outline=[])
        assert s.phase == "preparing" and "Outline" in s.notice and cam.current() is f
        s.command("pick", target="block", outline=box(55, 112, 31, 31))
        assert cam.picks[0].polygon and not s.notice
        assert rig.frame is None and cam.current() is None
        cam.frame = f
        assert cam.current() is None
        assert s.phase == "preparing" and not s.authorized
        rig.align.assert_not_called()
        rig.frame = f
        rig.online = rig.fresh = True
        f.labels = ["Tray"]
        assert Rig.missing(rig) == ["block selection"]
        f.cloud = scene()[1]
        assert "steady" in Rig.missing(rig)[0]
    finally:
        s.close()
