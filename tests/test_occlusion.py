import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from damascus.policy import Observation, batch
from damascus.rig import Rig
from damascus.session import Session
from damascus.targets import Pick, Targets
from tests.test_targets import POSE, TABLE, K, box, scene, select


def gripper(x, closed):
    tcp = np.eye(4)
    tcp[:3, 3] = ((x + 15.5 - 160) * 0.445 / 500, -0.007, 0.055)
    return tcp, closed


def covered_frame(targets, x=55, width=0, closed=False, remove_tray=False):
    image, depth = scene(x=x)
    if width:
        # A near arm passes over the selected object's silhouette and merges
        # with its left edge in RGB. The arm has the same dark color.
        image[74:156, x - 12 : x + width] = (13, 15, 17)
        depth[74:156, x - 12 : x + width] = 0.29
    if remove_tray:
        depth[:, 174:] = 0
    return targets.segment(image, depth, K, POSE, TABLE.z, gripper=gripper(x, closed))


@pytest.mark.parametrize("outlined", [False, True])
def test_arm_crosses_block_and_reveals_it(outlined):
    pick = Pick.trace(scene()[0], box(55, 112, 31, 31)) if outlined else select(68)
    t = Targets((pick, select(213)))
    assert covered_frame(t)[1] is not None
    _, cloud, labels = covered_frame(t, width=20)
    assert labels == ["Block", "Tray"] and t.tracking == "partial"
    np.testing.assert_allclose(cloud[:1024, 2], 0.055, atol=1e-6)
    assert t.estimate is None
    _, cloud, labels = covered_frame(t, width=36)
    assert cloud is None and labels == ["Tray"] and t.tracking == "covered"
    np.testing.assert_allclose(t.estimate[:1024, 2], 0.055, atol=1e-6)
    assert covered_frame(t, width=36, remove_tray=True)[1] is None
    assert t.estimate is None
    assert covered_frame(t)[1] is not None and t.tracking == "visible"
    assert t.estimate is None
    for kwargs in ({"missing": True}, {"hidden": True}):
        assert (
            t.segment(*scene(**kwargs), K, POSE, TABLE.z, gripper=gripper(55, False))[1]
            is None
        )
        assert t.estimate is None and t.tracking == "missing"


@pytest.mark.parametrize("outlined", [False, True])
def test_covered_block_follows_only_the_nearby_closed_measured_gripper(outlined):
    pick = Pick.trace(scene()[0], box(55, 112, 31, 31)) if outlined else select(68)
    t = Targets((pick, select(213)))
    covered_frame(t)
    for x in range(55, 137, 9):
        assert covered_frame(t, x=x, width=36, closed=True)[1] is None
        assert t.tracking == "covered"
        np.testing.assert_allclose(
            t.estimate[:1024, 0].mean(), gripper(x, True)[0][0, 3], atol=0.001
        )
    _, cloud, labels = covered_frame(t, x=x)
    assert t.tracking == "visible" and labels == ["Block", "Tray"]
    assert cloud is not None and t.estimate is None


def sample(t, estimated=False, x=0):
    cloud = np.zeros((2048, 3), "f")
    cloud[:1024, 0] = x
    return Observation([0] * 6, cloud, True, t, estimated)


def test_level_jaw_mask_keeps_small_dark_patch_then_verifies_cover():
    image, depth = scene()
    t = Targets((select(68), select(213)))
    assert t.segment(image, depth, K, POSE, TABLE.z)[1] is not None
    raw = depth.copy()
    # Both tips at the surface, with only 8% of the object peeking through.
    depth[112:144, 55:87] = 0
    depth[118:138, 68:72] = 0.445
    grip = gripper(55, True)
    _, cloud, _ = t.segment(image, depth, K, POSE, TABLE.z, gripper=grip, raw_depth=raw)
    assert t.tracking == "partial" and t.estimate is None
    assert t.quality["jawPct"] > 90 and t.quality["partPixels"] == 80
    np.testing.assert_allclose(cloud[:1024, 2], 0.055, atol=1e-6)
    depth[118:138, 68:72] = 0
    assert (
        t.segment(image, depth, K, POSE, TABLE.z, gripper=grip, raw_depth=raw)[1]
        is None
    )
    assert t.tracking == "covered" and t.estimate is not None
    # Identical invalid pixels without real jaw-depth evidence cannot certify cover.
    t.segment(image, depth, K, POSE, TABLE.z, gripper=grip, raw_depth=depth)
    assert t.tracking == "missing" and t.estimate is t.provisional is None
    assert covered_frame(t)[1] is not None and t.tracking == "visible"


def test_hand_only_pending_tray_requires_closer_obstruction_and_real_part():
    t = Targets((select(68), select(213)))
    covered_frame(t)
    image, depth = scene()
    region = np.s_[90:170, 174:290]
    for z in [0.36, 0, 0.5]:
        depth[region] = z
        _, cloud, labels = t.segment(
            image, depth, K, POSE, TABLE.z, gripper=gripper(55, True)
        )
        assert labels == ["Block"] and cloud is None and t.estimate is None
        assert t.quality["trayCovered"] == (z == 0.36)
        assert t.quality["trayShifted"] == (z == 0.50)
        assert (t.provisional is not None) == (z == 0.36)
        if z == 0.36:
            np.testing.assert_allclose(t.provisional[1024:, 2], 0.020, atol=1e-6)
    assert covered_frame(t)[1] is not None
    assert t.provisional is None


def test_provisional_never_counts_as_a_fresh_view_or_servo_observation():
    frame = SimpleNamespace(
        stamp=5,
        cloud=None,
        calibrated=True,
        tracking="missing",
        provisional=sample(5).cloud,
    )
    rig = SimpleNamespace(hand=False, frame=frame, history=[(5.01, [0] * 6, True)])
    assert Rig.observe(rig, allow_covered=True) is None
    rig.hand = True
    assert Rig.observe(rig) is None
    assert Rig.observe(rig, allow_covered=True).estimated
    frame.stamp += 0.2
    assert Rig.observe(rig, allow_covered=True) is None


def test_tracking_report_is_bounded_and_local(monkeypatch, tmp_path):
    path = tmp_path / "tracking.json"
    monkeypatch.setattr("damascus.session.TRACKING_REPORT", path)
    s = Session(None, Mock(ready=True), Mock(enabled=False))
    s.set("teaching", "running")
    for i in range(140):
        s.tracking_history.append({"stamp": i, "jawPct": 5})
    s.stop("Object tracking interrupted", error=True)
    s.pool.shutdown(wait=True)
    rows = json.loads(path.read_text())
    assert len(rows) == 100 and rows[0]["stamp"] == 40 and rows[-1]["stamp"] == 139
    s.close()


def test_covered_frame_is_never_a_live_query():
    r = SimpleNamespace(
        history=[(4.99, [0] * 6, True)],
        frame=SimpleNamespace(
            stamp=5,
            calibrated=True,
            tracking="covered",
            cloud=None,
            estimate=sample(5).cloud,
        ),
    )
    assert Rig.observe(r) is None
    assert Rig.observe(r, allow_covered=True).estimated
    r.frame.stamp = 5.2
    assert Rig.observe(r, allow_covered=True) is None


def test_empty_same_color_tray_cannot_confirm_a_projected_part():
    t = Targets((select(68), select(213)))
    for x in range(55, 206, 10):
        assert covered_frame(t, x=x, closed=True)[1] is not None
    # Lower the projected part to within 5 mm of the empty tray floor.
    tcp, closed = gripper(205, True)
    tcp[2, 3] -= 0.03
    _, cloud, labels = t.segment(
        *scene(hidden=True), K, POSE, TABLE.z, gripper=(tcp, closed)
    )
    assert cloud is None and labels == ["Tray"]
    assert not t.memory.intact and t.memory.matched is None


def test_only_reacquired_short_gaps_enter_a_take():
    s = Session(None, Mock(ready=True), Mock(enabled=False))
    try:
        s.record(sample(0, True), 0)
        assert not s.covered and not s.samples
        s.record(sample(0), 0)
        for i in range(1, 13):
            s.record(sample(i / 10, True), i / 10)
        assert len(s.samples) == 1 and len(s.covered) == 12
        s.record(sample(1.3), 1.3)
        assert len(s.samples) == 14 and s.bridged == 12 and not s.covered
        assert batch(s.samples, s.samples[0])["clouds"].shape == (14, 2048, 3)
        s.record(sample(1.4, True), 1.4)
        with pytest.raises(ValueError, match="expected location"):
            s.record(sample(1.5, x=0.1), 1.5)
        s.stop()
        assert not s.covered and len(s.samples) == 14
        with pytest.raises(ValueError, match="synchronized"):
            s.record(sample(3), 3)
        for i in range(14, 34):
            s.record(sample(i / 10, True), i / 10)
        with pytest.raises(ValueError, match="two seconds"):
            s.record(sample(3.4, True), 3.4)
        s.finish()
        assert s.phase == "error" and not s.covered
        s.policy.infer.assert_not_called()
    finally:
        s.close()
