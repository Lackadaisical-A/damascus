"""Exercise real PAUL pose calculations with synthetic IMUs, without a robot."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from damascus import rig, session
from tests.test_follower import Centered
from tests.test_session import advance
from wearable_test.configuration import save_model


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


def test_standalone_one_time_calibration_and_redo(station):
    s = station
    r = s.rig
    r.align = Mock()
    s.command("ranges")
    assert not s.authorized and s.ranges_only and s.capture_stage == "recenter"
    capture(s, "A")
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
    s.command("ranges")
    capture(s, "A")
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
    s.command("ranges")
    capture(s, "A")
    for pose in "CDF":
        s.command("click")
        capture(s, pose)
    assert s.phase == "range_ready" and s.capture_stage == "e" and "left" in s.notice
    s.rig.hub.boards["wroom"].epoch += 1
    advance(s, 0.1)
    assert s.phase == "error" and not s.authorized
    assert not s.rig.model.calibrated and s.rig.range_draft is None
    assert rig.MOUNTS.read_bytes() == before
