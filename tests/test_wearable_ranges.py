"""Exercise real PAUL pose calculations with synthetic IMUs, without a robot."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from damascus import rig, session
from robot_control.joints import BODY
from robot_control.wearable import URDF
from so101_sim.mapper import multiply
from tests.test_follower import Centered
from tests.test_session import advance
from wearable_test.configuration import save_model
from wearable_test.io import axis_q
from wearable_test.retarget import Retargeter


def wearable():
    r = rig.Rig()
    r.hub = Centered()
    r.hub.pose = "A"
    r.robot.bind_hub(r.hub)
    r.poll()
    return r


@pytest.fixture
def station(monkeypatch, tmp_path):
    monkeypatch.setattr(rig, "CACHE", tmp_path)
    monkeypatch.setattr(rig, "MOUNTS", tmp_path / "wearable.local.json")
    r = wearable()
    r.model.calibrate(r.hub.frame("A"), r.hub.frame("B"))
    save_model(r.model, rig.MOUNTS)
    r.model.invalidate_reference()
    s = session.Session(r, Mock(ready=False), Mock(enabled=False))
    yield s
    s.close()


def capture(s, pose):
    assert s.phase == "capture"
    s.rig.hub.pose = pose
    for _ in range(130):
        advance(s, 0.05)
        if s.phase != "capture":
            return
    pytest.fail(s.message)


def ranges(s):
    for i, pose in enumerate("CDEF"):
        assert s.phase == "range_ready" and s.capture_stage == pose.lower()
        s.command("confirm" if i % 2 else "click")
        capture(s, pose)


def recenter(s):
    s.command("ranges")
    assert s.phase == "range_ready" and s.capture_stage == "recenter"
    assert not s.authorized and s.ranges_only
    advance(s, 8)
    assert s.phase == "range_ready" and s.rig.capture is None
    s.command("click")
    capture(s, "A")


def lift_frame(hub, degrees):
    rotation = axis_q(1, -math.radians(degrees))
    return {
        key: multiply(multiply(hub.headings[key], rotation), mount)
        for key, mount in hub.mounts.items()
    }


@pytest.mark.parametrize("lift", [-2, 0, 0.01, 5, 8, 12, 20, 29.9, 30, 80])
def test_comfortable_lift_round_trip_and_control(station, lift):
    r = station.rig
    r.model.recenter(r.hub.frame("A"))
    for stage in "cdef":
        frame = lift_frame(r.hub, lift) if stage == "d" else r.hub.frame(stage.upper())
        r.learn_range(stage, frame)
    restored = wearable()
    try:
        assert restored.ranges_saved
        model = restored.model
        assert model.motion_ranges["shoulder_max_deg"] == pytest.approx(max(0, lift))
        model.recenter(restored.hub.frame("A"))
        arm = Retargeter(URDF)
        neutral = arm.neutral["shoulder_lift"]
        low, high = arm.limits["shoulder_lift"]

        def shoulder(degrees):
            geometry = model.geometry(lift_frame(restored.hub, degrees))
            goals = arm.targets(geometry, dict.fromkeys(BODY, False))
            assert all(math.isfinite(x) for x in goals.values())
            return goals["shoulder_lift"]

        assert shoulder(0) == pytest.approx(neutral)
        assert shoulder(-90) == pytest.approx(high)
        gain = math.degrees(neutral - shoulder(1))
        assert 0 < gain <= 6.00001
        if lift <= 6:
            assert gain == pytest.approx(1)
        if lift >= 30:
            assert shoulder(lift) == pytest.approx(low)
    finally:
        restored.close()


def test_four_stages_accept_forward_pose_for_optional_lift(station):
    s = station
    recenter(s)
    for pose in "CAEF":
        s.command("click")
        capture(s, pose)
    assert s.phase == "idle" and not s.authorized
    assert s.rig.ranges_saved and s.rig.range_angles == [125, 0, 40, 30]


def test_shoulder_accepts_bent_elbow_and_moving_hand(station):
    s = station
    recenter(s)
    s.command("click")
    capture(s, "C")
    r = s.rig
    # A 125 degree elbow bend previously blocked a completely level shoulder.
    r.model.capture_motion_range("D", r.hub.frame("C"))
    assert r.model.motion_ranges["shoulder_max_deg"] == 0
    # The upper arm stays at 12 degrees while the hand and forearm move.
    upper = lift_frame(r.hub, 12)["s3_imu1"]
    s.command("click")
    advance(s, 0.51)
    r.capture = {
        key: [upper] * 35
        if key == "s3_imu1"
        else [r.hub.frame(pose)[key] for pose in "AC" * 17]
        for key in r.capture
    }
    s.finish_capture()
    assert s.phase == "range_ready" and s.capture_stage == "e"
    assert r.range_angles == [125, 12, None, None]
    assert not r.started


def test_unsteady_shoulder_retries_and_zero_lift_uses_reference(station):
    s = station
    recenter(s)
    s.command("zero_lift")
    assert s.capture_stage == "c" and s.rig.range_draft is None
    s.command("click")
    capture(s, "C")
    s.command("confirm")
    advance(s, 0.51)
    for i in range(42):
        s.rig.hub.pose = "A" if i % 2 else "D"
        advance(s, 0.05)
    assert s.phase == "range_ready" and s.capture_stage == "d" and s.notice
    s.command("zero_lift")
    assert s.capture_stage == "e" and not s.notice and not s.authorized
    assert s.rig.range_angles == [125, 0, None, None]
    s.command("zero_lift")
    assert s.capture_stage == "e"
    for pose in "EF":
        s.command("click")
        capture(s, pose)
    assert s.phase == "idle" and not s.rig.started
    restored = wearable()
    try:
        assert restored.ranges_saved and restored.range_angles == [125, 0, 40, 30]
    finally:
        restored.close()


def test_standalone_one_time_calibration_and_redo(station):
    s = station
    r = s.rig
    r.align = Mock()
    recenter(s)
    s.command("click")
    capture(s, "A")  # no elbow bend
    assert "Bend" in s.notice and not r.ranges_saved
    ranges(s)
    assert s.phase == "idle" and not s.ranges_only and not s.authorized
    assert not r.started and r.ranges_saved
    assert r.range_angles == [125, 80, 40, 30]
    assert s.view()["rangesSaved"]
    original = rig.MOUNTS.read_bytes()
    restored = wearable()
    try:
        assert restored.ranges_saved and restored.range_angles == r.range_angles
        assert not restored.model.calibrated  # never restore a stale heading
    finally:
        restored.close()
    recenter(s)
    s.command("click")
    capture(s, "C")
    assert s.capture_stage == "d" and r.range_angles == [125, None, None, None]
    s.command("stop")
    assert r.range_angles == [125, 80, 40, 30] and r.range_draft is None
    assert rig.MOUNTS.read_bytes() == original
    r.align.assert_not_called()


def test_first_setup_guides_then_skips_ranges_on_next_take(station):
    s = station
    r = s.rig
    s.policy.ready = True
    r.connect = Mock()
    r.align = Mock()
    r.missing = Mock(return_value=[])
    poll = r.poll

    def online():
        poll()
        r.online = True
        r.frame = SimpleNamespace(calibrated=True)

    r.poll = online
    for first in (True, False):
        s.command("prepare")
        advance(s, 2)
        assert s.phase == "ready" and not s.authorized
        s.command("click")
        capture(s, "A")
        if first:
            ranges(s)
            assert s.phase == "return"
            r.align.assert_not_called()
            r.hub.pose = "A"
            advance(s, 0.1)
        assert s.phase == "countdown"
        advance(s, 3.1)
        assert s.phase == "aligning"
        s.command("stop")
    assert r.align.call_count == 2


def test_board_restart_aborts_draft_and_wrong_side_retries(station):
    s = station
    before = rig.MOUNTS.read_bytes()
    recenter(s)
    for pose in "CDF":
        s.command("click")
        capture(s, pose)
    assert s.phase == "range_ready" and s.capture_stage == "e" and "left" in s.notice
    s.rig.hub.boards["wroom"].epoch += 1
    advance(s, 0.1)
    assert s.phase == "error" and not s.authorized
    assert not s.rig.model.calibrated and s.rig.range_draft is None
    assert rig.MOUNTS.read_bytes() == before
