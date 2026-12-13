"""Replay intermittent visibility using the real Stack controller and a fake arm."""

import asyncio
import time
from threading import Event

import cv2
import numpy as np
import pytest

from damascus.stack_plan import StackLayout, aligned
from damascus.stack_run import StackTransfer, wait_for_layout
from damascus.stack_vision import RingDisplay, measure_stack, project, shape
from robot_control.joints import JOINTS
from robot_control.transfer import Route
from tests.test_stack import K, T, picture
from tests.test_transfer import station


@pytest.fixture
def checked(monkeypatch, tmp_path):
    # Session.close can flush a completed or interrupted run from the pool.
    # Never let fake encoder events replace a real controller report.
    monkeypatch.setattr("damascus.transfer.BASE", tmp_path)
    s, _ = station()
    try:
        rig = s.rig
        layout = StackLayout.example(s.workspace.z)
        q = aligned(layout, layout.ring, layout.floor + 0.158, 38)
        raw = rig.encoder.raw_pose(q, rig.grip_bounds)
        rig.pose = q
        rig.frame.stack = {"ring": layout.ring, "peg": layout.peg, "issues": []}
        rig.frame.cloud = None
        rig.state["positions"] = dict(zip(JOINTS, raw, strict=True))

        def fresh():
            stamp = rig.frame.stamp = time.perf_counter()
            rig.history = [(stamp - i / 50, q, True) for i in range(10)]

        fresh()
        transfer = s.transfer = StackTransfer(s)
        transfer.route = Route(
            raw,
            (("Approach", raw), ("Set opening", raw)),
            (*rig.encoder.limits, rig.grip_bounds),
        )
        owner = object()

        def held(seconds, *, new=True):
            if new:
                fresh()
            s.now = transfer.watch = transfer.entered + seconds
            transfer.tick(s)

        yield s, transfer, owner, held, fresh
    finally:
        s.close()


def confirm(s, t, owner):
    s.command("transfer_begin", owner=owner, token=t.ticket, clear=True)
    assert s.phase == "transfer"


def test_view_can_blink_at_end_of_countdown_but_must_settle_before_enable(checked):
    s, t, owner, held, _ = checked
    confirm(s, t, owner)
    f = s.rig.frame
    del f.stack["ring"]
    f.stable = False
    held(2.0)
    held(2.88)
    s.rig.robot.begin_transfer.assert_not_called()
    f.stack["ring"] = t.layout.ring
    held(3.10)
    s.rig.robot.begin_transfer.assert_not_called()
    f.stable = True
    held(3.29)
    s.rig.robot.begin_transfer.assert_called_once_with(t.ticket, t.route)


@pytest.mark.parametrize(
    "fault", ["timeout", "lost hold", "release", "stale", "moved", "raised"]
)
def test_grace_does_not_override_invalid_start_or_lost_hold(checked, fault):
    s, t, owner, held, _ = checked
    confirm(s, t, owner)
    f = s.rig.frame
    del f.stack["ring"]
    held(2.0)
    if fault == "release":
        s.command("transfer_end", owner=owner, token=t.ticket)
        assert s.phase == "stopped" and s.transfer is None
    elif fault == "lost hold":
        s.now += 0.25
        with pytest.raises(ValueError, match="held button"):
            t.tick(s)
    elif fault == "stale":
        f.stamp -= 0.30
        with pytest.raises(ValueError, match="fresh"):
            held(2.1, new=False)
    elif fault == "moved":
        f.stack["peg"] = np.add(t.layout.peg, [0.006, 0, 0])
        with pytest.raises(ValueError, match="moved"):
            held(2.1)
    elif fault == "raised":
        f.stack["liftedRing"] = np.add(t.layout.ring, [0, 0, 0.08])
        with pytest.raises(ValueError, match="Set the ring down"):
            held(2.1)
    else:
        with pytest.raises(ValueError, match="did not recover"):
            held(3.1)
    s.rig.robot.begin_transfer.assert_not_called()


def test_preflight_restarts_streak_on_occlusion(checked):
    s, t, _, _, fresh = checked
    f = s.rig.frame

    async def run():
        async def feed():
            for n in range(1, 7):
                await asyncio.sleep(0.035)
                if n == 2:
                    del f.stack["peg"]
                if n == 4:
                    f.stack["peg"] = t.layout.peg
                fresh()

        publisher = asyncio.create_task(feed())
        result = await wait_for_layout(s, Event(), t, count=3)
        assert result is t and publisher.done()
        await publisher

    asyncio.run(run())
    s.rig.robot.begin_transfer.assert_not_called()


@pytest.mark.parametrize("hidden", ["ring", "peg", "marker"])
def test_late_blink_preserves_waypoint_but_discards_the_old_proof(checked, hidden):
    s, t, owner, held, _ = checked
    confirm(s, t, owner)
    held(2.0)
    rig = s.rig
    rig.state.update(
        enable_request={"id": t.ticket, "ok": True}, scan_index=0, scan_settled=True
    )
    held(2.1)
    held(4.75)
    held(4.85)
    assert len(t.readings) == 2
    if hidden == "marker":
        rig.frame.lock_data = None
    else:
        del rig.frame.stack[hidden]
    held(4.95)
    held(5.77)
    assert t.index == 0 and not t.readings and "Holding" in s.message
    assert all(c.args == (t.ticket, 0) for c in rig.robot.refresh_scan.call_args_list)
    rig.frame.lock_data = (1,)
    rig.frame.stack.update(ring=t.layout.ring, peg=t.layout.peg)
    held(5.88)
    held(5.89, new=False)
    assert len(t.readings) == 1
    held(5.96)
    assert t.index == 0
    held(6.03)
    assert t.index == 1
    rig.robot.refresh_scan.assert_called_with(t.ticket, 1)


def test_carry_recovers_from_occlusion_only_on_new_jaw_evidence(checked, monkeypatch):
    s, t, owner, held, _ = checked
    raw = t.route.origin
    t.route = Route(raw, (("Lift", raw), ("Clear post", raw)), t.route.limits)
    confirm(s, t, owner)
    held(2.0)
    rig = s.rig
    rig.state.update(
        enable_request={"id": t.ticket, "ok": True}, scan_index=0, scan_settled=True
    )
    held(2.1)
    del rig.frame.stack["ring"]
    rig.frame.stack["lastRing"] = t.layout.ring
    monkeypatch.setattr("damascus.stack_run.carried", lambda *args: False)
    held(2.15)
    rig.frame.stack["liftedRing"] = np.add(t.layout.ring, [0, 0, 0.08]).tolist()
    held(3.0)
    assert t.lift is None and t.index == 0 and not t.readings
    monkeypatch.setattr("damascus.stack_run.carried", lambda *args: True)
    held(3.05)
    held(3.13)
    assert t.lift is None and t.index == 0
    held(3.21)
    assert t.lift == "lifted" and t.index == 1


def test_continuous_loss_cannot_extend_the_waypoint_indefinitely(checked):
    s, t, owner, held, _ = checked
    confirm(s, t, owner)
    held(2)
    s.rig.state.update(
        enable_request={"id": t.ticket, "ok": True}, scan_index=0, scan_settled=True
    )
    held(2.1)
    del s.rig.frame.stack["ring"]
    for i in range(1, 30):
        held(2.1 + i / 10)
    with pytest.raises(ValueError, match="ring opening"):
        held(5.2)
    assert not t.readings and t.index == 0


def test_lifted_ring_has_height_without_a_fake_table_pickup():
    layout = StackLayout.example(-0.181)
    rgb, d = picture(layout)
    rgb[:] = 230
    center = np.add(layout.ring, [0, 0, 0.085])
    contour = np.rint(shape(center, K, T, True)).astype("i")
    cv2.fillConvexPoly(rgb, contour, (23,) * 3)
    u, v = np.rint(project(center + [0, 0, 0.009], K, T)).astype(int)
    cv2.ellipse(rgb, (u, v), (10, 8), 0, 0, 360, (215,) * 3, -1)
    # Some of the black wall has no depth return, like the real hand test.
    wall = rgb[:, :, 0] < 70
    d[wall] *= (center[2] + 0.009 - T[2, 3]) / (layout.floor - T[2, 3])
    d[wall & (np.arange(d.shape[1])[None, :] > u + 6)] = 0
    report = measure_stack(rgb, d, K, T, layout.floor, 0, rgb.copy())
    assert "ring" not in report and report["issues"]
    np.testing.assert_allclose(report["liftedRing"], center, atol=0.003)
    d[wall] = 0
    assert "liftedRing" not in measure_stack(rgb, d, K, T, layout.floor, 0, rgb.copy())


def test_display_memory_expires_and_never_becomes_motor_evidence():
    display = RingDisplay()
    pos = [0.26, 0.06, -0.096]
    display.update({"liftedRing": pos}, 1)
    for stamp in (1.1, 1.89, 1.99):
        view = {}
        display.update(view, stamp)
        assert (
            view["lastRing"] == pos and "ring" not in view and "liftedRing" not in view
        )
    view = {}
    display.update(view, 2.0)
    assert view == {}
    display.update({"ring": pos}, 3)
    display.update({"ambiguousRing": True}, 3.1)
    display.update(view, 3.2)
    assert view == {}
