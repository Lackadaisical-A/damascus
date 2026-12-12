from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from damascus import session, voice
from robot_control.gestures import ClickGestures


def gestures(changes):
    button = ClickGestures()
    return [
        event for t, down, epoch in changes if (event := button.update(down, epoch, t))
    ]


def test_gestures_are_mutually_exclusive():
    click = [(0, 0, 1), (0.10, 1, 1), (0.14, 1, 1), (0.21, 0, 1), (0.25, 0, 1)]
    assert gestures(click) == []
    assert gestures(click + [(0.65, 0, 1)]) == ["click"]
    assert gestures(
        click + [(0.33, 1, 1), (0.38, 1, 1), (0.48, 0, 1), (0.52, 0, 1), (1.0, 0, 1)]
    ) == ["voice"]
    assert gestures(
        click
        + [(0.33, 1, 1), (0.38, 1, 1), (1.2, 1, 1), (1.3, 0, 1), (1.4, 0, 1), (2, 0, 1)]
    ) == ["stop"]
    assert (
        gestures(click + [(0.33, 1, 2), (0.50, 0, 2), (0.58, 0, 2), (1.0, 0, 2)]) == []
    )


@pytest.fixture
def studio(monkeypatch):
    monkeypatch.setattr(voice, "key", lambda: "test")
    policy = Mock(ready=True, message="OK")
    policy.infer.return_value = {"frames": [{"reachable": True}] * 8}
    s = session.Session(None, policy, Mock(enabled=False))
    yield s
    s.close()


def advance(s, t):
    s.last_heartbeat = s.now + t
    s.tick(s.now + t)


def test_voice_and_manual_share_the_same_gate(studio, monkeypatch):
    s = studio
    monkeypatch.setattr(voice, "listen", lambda cancel, meter: b"audio")
    monkeypatch.setattr(
        voice, "interpret", lambda data: ("prepare", "Help me train PAUL")
    )
    s.command("voice")
    s.voice_job.result(timeout=2)
    advance(s, 0.1)
    assert s.phase == "preparing"
    advance(s, 2)
    assert s.phase == "ready" and not s.authorized
    assert "Click once" in s.message
    advance(s, 12)
    assert s.phase == "ready"
    s.command("click")
    assert s.phase == "capture" and s.authorized
    advance(s, 1.6)
    assert s.phase == "countdown"
    advance(s, 3.1)
    assert s.phase == "aligning"
    advance(s, 0.7)
    assert s.phase == "teaching"
    for _ in range(20):
        advance(s, 0.11)
    s.command("click")
    assert not s.authorized
    s.job.result(timeout=2)
    advance(s, 0.1)
    assert s.phase == "preview" and len(s.view()["prediction"]["frames"]) == 8
    assert s.policy.infer.call_args.args[1] is s.samples[0]
    s.command("prepare")
    assert not s.samples and s.prediction is None


def test_stale_voice_and_heartbeat_cannot_enable(studio):
    s = studio
    pending = s.voice_job = Future()
    s.voice_rev = s.revision
    s.command("stop")
    pending.set_result(("prepare", "late"))
    advance(s, 5)
    assert s.phase == "stopped"
    s.command("confirm")
    assert not s.authorized
    s.command("prepare")
    advance(s, 2)
    s.command("confirm")
    s.tick(s.now + 2)
    assert s.phase == "error" and not s.authorized


def test_bad_equipment_blocks_alignment(studio):
    s = studio
    s.policy.ready = False
    s.command("prepare")
    advance(s, 2)
    s.command("click")
    assert s.phase == "preparing" and not s.authorized


def test_board_reboot_cancels_pending_alignment(studio):
    s = studio
    rig = s.rig = Mock()
    s.sim = False
    rig.poll.return_value = None
    rig.missing.return_value = []
    rig.reset_detected = False
    rig.frame = SimpleNamespace(calibrated=True)
    s.command("prepare")
    advance(s, 2)
    s.command("confirm")
    rig.reset_detected = True
    advance(s, 0.1)
    assert s.phase == "error" and not s.authorized
    rig.stop.assert_called()
    rig.align.assert_not_called()
