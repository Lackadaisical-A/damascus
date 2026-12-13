"""Replay intermittent visibility using the real Stack controller and a fake arm."""

import asyncio
import time
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from damascus.policy import tool
from damascus.stack_plan import (
    StackLayout,
    aligned,
    center_of_grip,
    contact_center,
    moves,
    plan_stack,
    recenter_stack,
    retry_stack,
)
from damascus.stack_run import (
    CARRY,
    StackTransfer,
    clear_through_grip,
    on_stand,
    verify_waypoint,
    wait_for_layout,
)
from damascus.stack_vision import RingDisplay, measure_stack, project, shape
from robot_control.joints import JOINTS
from robot_control.transfer import Route
from tests.test_stack import PROJECTION, K, T, picture
from tests.test_transfer import station


def test_measured_grip_uses_slide_to_actual_fixed_pad_and_does_not_certify_lift():
    layout = StackLayout(
        (0.239935, 0.048358, -0.18338), (0.2177, 0.176885, -0.18338), -0.18338, 1.8
    )
    pose = [-13.45131, 82.113, -22.7016, 30.89001, 0.01073, 1.047806]
    view = SimpleNamespace(stack={})
    verify_waypoint("Straddle", view, [*pose[:5], 18.14014], layout)
    from damascus.stack_plan import rim_distances

    assert rim_distances([*pose[:5], layout.pinch], layout.grasped)[1] < -1.25
    where = contact_center(pose, layout)
    assert where[2] == layout.pickup[2]
    assert np.linalg.norm(where - layout.pickup) == pytest.approx(0.0099, abs=0.0001)
    verify_waypoint("Grip", view, pose, layout)
    with pytest.raises(ValueError, match="alignment"):
        verify_waypoint("Grip", view, [*pose[:5], 10.0], layout)
    with pytest.raises(ValueError, match="position|center|height|slide"):
        verify_waypoint("Grip", view, [pose[0] + 4, *pose[1:]], layout)
    with pytest.raises(ValueError, match="verified"):
        verify_waypoint(
            "Clear post", SimpleNamespace(stack={"peg": layout.peg}), pose, layout
        )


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
            rig.history = [(stamp - i / 50, rig.pose, True) for i in range(10)]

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
        s.pool.shutdown(wait=True)


def confirm(s, t, owner):
    s.command("transfer_begin", owner=owner, token=t.ticket, clear=True)
    assert s.phase == "transfer", s.notice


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
        with pytest.raises(ValueError, match="console heartbeat"):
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


def test_local_surface_lifts_only_the_pick_and_stays_fixed_for_retry(checked):
    s, t, _, _, fresh = checked
    rig = s.rig
    view = rig.frame.stack
    view.update(supportPct=89, supportOffsetMm=1.92)

    async def run():
        async def feed():
            for height in (2.18, 1.97, 2.03, 2.25, 2.05):
                await asyncio.sleep(0.05)
                view["supportOffsetMm"] = height
                fresh()

        fresh()
        publisher = asyncio.create_task(feed())
        result = await wait_for_layout(s, Event())
        await publisher
        return result

    updated = asyncio.run(run())
    scene = updated.layout
    assert scene is updated.reviewed and scene.surface_mm == 2.0
    assert scene.ring == t.layout.ring and scene.peg == t.layout.peg
    assert scene.pickup[2] == pytest.approx(scene.floor + 0.002)
    original = dict(moves(t.layout, rig.pose))
    adjusted = dict(moves(scene, rig.pose))
    assert adjusted["Thread"] == original["Thread"]
    assert (
        tool(adjusted["Grip"])[2, 3] - tool(original["Grip"])[2, 3]
    ) == pytest.approx(0.002, abs=0.0001)
    route, preview = plan_stack(scene, rig.pose, t.encoder, t.grip_bounds)
    assert preview["surfaceMm"] == 2.0
    assert min(preview["insertionMm"]) >= 9
    assert preview["ring"] == scene.pickup.tolist()
    retry, revised = retry_stack(route, 7, np.add(scene.ring, [-0.012, -0.005, 0]))
    assert retry.surface_mm == 2.0
    assert route.goals[-5:] == revised.goals[-5:]
    view["supportOffsetMm"] = 3.1
    fresh()
    with pytest.raises(ValueError, match="surface|measurement"):
        updated.check_start(s)
    rig.robot.begin_transfer.assert_not_called()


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


@pytest.mark.parametrize(
    "load,position,expected", [(36, 1713, "lifted"), (28, 1711, "unconfirmed")]
)
def test_grip_to_peg_uses_telemetry_and_never_recaptures(
    checked, monkeypatch, load, position, expected
):
    s, t, owner, held, fresh = checked
    rig = s.rig
    t.route, _ = plan_stack(t.layout, rig.pose, t.encoder, t.grip_bounds)
    fresh()
    confirm(s, t, owner)
    held(2)
    rig.state.update(enable_request={"id": t.ticket, "ok": True}, scan_settled=True)

    def reject(*args, **kwargs):
        pytest.fail("Tried to segment a held ring or recapture a missed one")

    monkeypatch.setattr("damascus.stack_run.carried", reject)
    monkeypatch.setattr("damascus.stack_run.clear_through_grip", reject)
    monkeypatch.setattr(t, "missed_ring", reject)
    t.index = 5
    for index in range(5, 12):
        label, raw = t.route.goals[index]
        assert t.index == index
        rig.pose = t.decode(raw)
        if index < 11:
            rig.pose[5] = 100 * (position - 1704) / 1527
        rig.state.update(
            scan_index=index, scan_jaw_goal=1707, positions={"gripper": position}
        )
        rig.state["loads"]["gripper"] = load
        for i in range(9):
            stamp = 2.1 + (index - 5) * 0.45 + i * 0.05
            rig.state["scan_settled"] = i >= 5
            rig.state["sample_time"] = stamp
            held(stamp)
            if t.index != index:
                break
        assert t.index == index + 1, label
        if label == "Grip":
            assert rig.camera.stack_carry is t.layout
            rig.frame.stack = {"peg": t.layout.peg, "carryMode": True}
        if label in CARRY:
            assert t.lift == expected
    assert rig.camera.stack_carry is None and t.tries == 1


def test_carry_recovers_from_occlusion_only_on_new_jaw_evidence(checked, monkeypatch):
    s, t, owner, held, _ = checked
    raw = t.route.origin
    t.route = Route(raw, (("Lift", raw), ("Clear post", raw)), t.route.limits)
    confirm(s, t, owner)
    held(2.0)
    rig = s.rig
    # Enter just after the Grip checkpoint, with the measured jaw opening.
    rig.pose = [*rig.pose[:5], t.layout.pinch]
    t.grasp_opening = t.layout.pinch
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
    assert rig.camera.stack_carry is t.layout
    s.command("transfer_end", owner=owner, token=t.ticket)
    assert rig.camera.stack_carry is None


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


def test_closed_loop_pickup_rechecks_a_new_sweep_and_observes_again(checked):
    s, t, owner, held, fresh = checked
    rig = s.rig
    old, _ = plan_stack(t.layout, rig.pose, t.encoder, t.grip_bounds)
    t.route = old
    fresh()
    confirm(s, t, owner)
    held(2)
    rig.state.update(enable_request={"id": t.ticket, "ok": True}, scan_settled=True)
    for idx in [0, 1]:
        rig.state["scan_index"] = idx
        rig.pose = t.decode(old.goals[idx][1])
        if idx == 1:
            rig.frame.stack["ring"] = tuple(np.add(t.layout.ring, [0.002, -0.001, 0]))
        for i in range(4):
            held(2.1 + idx + i / 10)
    assert t.index == 1 and t.job is not None and t.route is old
    t.job.result(timeout=8)
    held(4)
    assert not t.readings
    held(4.1)
    held(4.2)
    held(4.25, new=False)
    assert t.index == 1 and t.route is old
    held(4.3)
    assert t.index == 2 and t.layout.ring == rig.frame.stack["ring"]
    assert t.route.goals[:2] == old.goals[:2]
    assert t.route.goals[2][0] == "Recenter"
    assert t.route.guard is old.guard and t.route.origin == old.origin
    assert t.route.goals[5][1] != old.goals[4][1]
    assert t.route.goals[9:] == old.goals[8:]
    rig.robot.refresh_scan.assert_called_with(t.ticket, 2, continuation=t.route)
    rig.pose = t.decode(t.route.goals[2][1])
    rig.state["scan_index"] = 2
    for i in range(4):
        held(4.4 + i / 10)
    assert t.index == 3 and t.route.goals[3][0] == "Lower"
    with pytest.raises(ValueError, match="outside"):
        recenter_stack(t.route, t.layout, t.layout.ring)
    for shift in ([0.0031, 0, 0], [0, 0, 0.0001], [0, np.nan, 0]):
        with pytest.raises(ValueError, match="outside"):
            recenter_stack(old, t.reviewed, np.add(t.reviewed.ring, shift))


def test_confirmed_miss_requires_two_views_and_a_fresh_checked_retry(
    checked, monkeypatch
):
    s, t, owner, held, fresh = checked
    rig = s.rig
    t.route, _ = plan_stack(t.layout, rig.pose, t.encoder, t.grip_bounds)
    old = t.route
    fresh()
    confirm(s, t, owner)
    held(2)
    rig.state.update(enable_request={"id": t.ticket, "ok": True}, scan_settled=True)

    def arrive(index):
        rig.state["scan_index"] = t.index = index
        rig.pose = t.decode(t.route.goals[index][1])
        t.grasp_opening = rig.pose[5]

    arrive(6)
    view = rig.frame.stack
    moved = tuple(np.add(t.layout.ring, [-0.014, -0.008, 0]))
    view.update(ring=moved, ringFit=93, supportOffsetMm=0.4, supportPct=90)
    monkeypatch.setattr("damascus.stack_run.carried", lambda *args: False)
    monkeypatch.setattr("damascus.stack_run.clear_through_grip", lambda *args: False)
    for i in range(4):
        held(2.1 + i / 10)
    assert t.lift == "miss" and t.index == 7 and t.route is old and t.tries == 1
    assert t.route.goals[7][0] == "Clear post"
    arrive(7)
    for i in range(4):
        held(2.5 + i / 10)
    assert t.job is None and t.index == 7 and not t.readings
    monkeypatch.setattr("damascus.stack_run.clear_through_grip", lambda *args: True)
    for i in range(3):
        held(2.9 + i / 10)
    assert t.job is not None and t.route is old
    t.job.result(timeout=8)
    # Reproduce the shoulder settling during the missed lift's hover check.
    rig.state["scan_settled"] = False
    rig.pose[1] -= 0.61
    held(3.14)
    assert t.index == 7 and not t.readings
    rig.robot.refresh_scan.assert_called_with(t.ticket, 7)
    rig.state["scan_settled"] = True
    held(3.18)
    held(3.2)
    held(3.3)
    held(3.4)
    held(3.45, new=False)
    assert t.route is old and t.index == 7
    held(3.5)
    assert t.index == 8 and t.tries == 2 and t.lift is None
    assert t.layout.ring == moved and t.layout.peg == t.reviewed.peg
    assert t.route.guard.retry_of is old.guard
    assert t.route.goals[:8] == old.goals[:8]
    assert t.route.goals[8][0] == "Approach" and t.route.goals[-5:] == old.goals[-5:]
    rig.robot.refresh_scan.assert_called_with(t.ticket, 8, continuation=t.route)
    arrive(14)
    held(4)
    held(4.1)
    held(4.2)
    with pytest.raises(ValueError, match="after two attempts"):
        held(4.3)
    assert t.index == 14 and t.job is None


@pytest.mark.parametrize(
    "fault",
    ["unknown", "ambiguous", "outside", "raised", "load", "carried", "height", "peg"],
)
def test_ambiguous_miss_never_requests_a_retry(checked, monkeypatch, fault):
    s, t, _, _, _ = checked
    f = s.rig.frame
    view = f.stack
    view.update(ringFit=93, supportOffsetMm=0.4, supportPct=90)
    if fault == "unknown":
        del view["ring"]
        view["lastRing"] = t.layout.ring
    elif fault == "ambiguous":
        view["ambiguousRing"] = True
    elif fault == "outside":
        view["ring"] = np.add(t.layout.ring, [-0.021, 0, 0])
    elif fault == "raised":
        view["liftedRing"] = np.add(t.layout.ring, [0, 0, 0.08])
    elif fault == "height":
        view["supportOffsetMm"] = 2.1
    elif fault == "peg":
        view["peg"] = np.add(t.layout.peg, [0.004, 0, 0])
    monkeypatch.setattr("damascus.stack_run.carried", lambda *args: fault == "carried")
    monkeypatch.setattr("damascus.stack_run.clear_through_grip", lambda *args: True)
    with pytest.raises(ValueError):
        t.missed_ring(f, s.rig.pose, 101 if fault == "load" else 0, high=True)
    assert t.job is None and t.tries == 1


@pytest.mark.parametrize("case", ["small", "timeout", "drift", "release"])
def test_settling_requires_fresh_views_and_keeps_the_same_watchdog(checked, case):
    s, t, owner, held, _ = checked
    confirm(s, t, owner)
    held(2)
    rig = s.rig
    rig.state.update(
        enable_request={"id": t.ticket, "ok": True}, scan_index=0, scan_settled=True
    )
    held(2.1)
    held(2.2)
    held(2.3)
    assert len(t.readings) == 2
    rig.state["scan_settled"] = False
    rig.pose[1] -= 0.58
    held(2.4)
    assert not t.readings and t.index == 0
    if case == "timeout":
        with pytest.raises(ValueError, match="did not settle"):
            held(4.1)
    elif case == "drift":
        rig.pose[1] -= 0.6
        with pytest.raises(ValueError, match="drifted"):
            held(2.5)
    elif case == "release":
        s.command("transfer_end", owner=owner, token=t.ticket)
        assert s.phase == "stopped" and s.transfer is None
    else:
        rig.state["scan_settled"] = True
        held(3.0)
        held(3.05, new=False)
        assert not t.readings
        held(3.1)
        held(3.2)
        assert t.index == 0
        held(3.3)
        assert t.index == 1


def test_noisy_centers_do_not_replan_or_advance(checked):
    s, t, owner, held, _ = checked
    confirm(s, t, owner)
    held(2)
    s.rig.state.update(
        enable_request={"id": t.ticket, "ok": True}, scan_index=0, scan_settled=True
    )
    for i, shift in enumerate((0, -0.002, 0.002, 0.001)):
        s.rig.frame.stack["ring"] = np.add(t.layout.ring, [shift, 0, 0])
        held(2.1 + i / 10)
    assert t.index == 0 and t.job is None and not t.readings
    assert "disagree" in t.reason


def test_carry_skips_ring_search_and_keeps_real_peg_tracking(monkeypatch):
    layout = StackLayout.example(-0.181)
    rgb, d = picture(layout)

    def forbidden(*args, **kw):
        pytest.fail("An occluded carry must not search for the ring")

    for fn in ("find_pair", "lifted_ring", "shadow_rings"):
        monkeypatch.setattr("damascus.stack_vision." + fn, forbidden)
    monkeypatch.setattr("damascus.stack_run.carried", forbidden)
    poses = dict(moves(layout, [0] * 6))
    for label in CARRY:
        pose = poses[label]
        view = measure_stack(
            rgb, d, K, T, layout.floor, 0, rgb.copy(), carry=layout, tcp=tool(pose)
        )
        assert view["carryMode"] and "ring" not in view and not view["issues"]
        np.testing.assert_allclose(view["carriedRing"], center_of_grip(pose, layout))
        frame = SimpleNamespace(stack=view, lock_data=None)
        with pytest.raises(ValueError, match="never verified"):
            verify_waypoint(label, frame, pose, layout)
        verify_waypoint(label, frame, pose, layout, lifted=True)
        view["peg"] = np.add(layout.peg, [0.006, 0, 0])
        with pytest.raises(ValueError, match="Peg moved"):
            verify_waypoint(label, frame, pose, layout, lifted=True)
    absent = measure_stack(rgb, d * 0, K, T, layout.floor, 0, rgb.copy(), carry=layout)
    assert "peg" not in absent and "carriedRing" not in absent


@pytest.mark.parametrize("fault", ["empty", "slip", "occluded"])
def test_carry_watches_the_grip_and_distinguishes_unknown_depth(checked, fault):
    s, t, owner, held, fresh = checked
    rig = s.rig
    pose = dict(moves(t.layout, [0] * 6))["Clear post"]
    raw = t.encoder.raw_pose(pose, t.grip_bounds)
    grip = (*t.route.origin[:5], raw[5])
    t.route = Route(
        t.route.origin,
        (("Grip", grip), ("Clear post", raw), ("Over peg", raw)),
        t.route.limits,
    )
    # The offline IK calculation above can outlast the 250 ms camera window.
    fresh()
    confirm(s, t, owner)
    held(2)
    t.index = 1
    t.lift = "lifted"
    t.grasp_opening = pose[5]
    rig.pose = pose
    rig.state.update(
        enable_request={"id": t.ticket, "ok": True},
        scan_index=t.index,
        scan_settled=True,
    )
    f = rig.frame
    f.projection = t.projection = PROJECTION
    f.stack = {"peg": t.layout.peg, "carryMode": True}
    f.color, depth = picture(t.layout)
    f.color[:] = 230
    f.images = SimpleNamespace(depth=depth)
    held(2.1)
    if fault == "slip":
        rig.pose = [*pose[:5], pose[5] + 1.5]
        with pytest.raises(ValueError, match="slip"):
            held(2.2)
    elif fault == "empty":
        held(2.2)
        held(2.23, new=False)
        with pytest.raises(ValueError, match="dropped"):
            held(2.3)
    else:
        for i, z in enumerate((0.0, 0.22, 0.0)):
            depth.fill(z)
            assert not clear_through_grip(f, pose, t.layout)
            held(2.2 + i / 10)
        assert t.index == 2


def test_placement_needs_new_depth_around_post():
    layout = StackLayout.example(-0.181)
    pose = dict(moves(layout, [0] * 6))["Withdraw"]
    rgb, d = picture(layout)
    frame = SimpleNamespace(
        stack={"peg": layout.peg},
        lock_data=(T, d, K, layout.floor),
        projection=PROJECTION,
        color=rgb,
        images=SimpleNamespace(depth=d),
    )
    assert not on_stand(frame, pose, layout)
    for z in np.linspace(0.015, 0.024, 22):
        angle = np.linspace(0, np.pi * 2, 320)
        pts = np.array(layout.peg) + np.column_stack(
            (0.018 * np.sin(angle), 0.018 * np.cos(angle), np.full(len(angle), z))
        )
        x, y = np.rint(project(pts, K, T)).astype(int).T
        d[y, x] = ((pts - T[:3, 3]) @ T[:3, :3])[:, 2]
        rgb[y, x] = 25
    assert on_stand(frame, pose, layout)
    frame.stack["carryMode"] = True
    assert not on_stand(frame, pose, layout)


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


@pytest.mark.parametrize(
    "change",
    [
        "fresh",
        "aligning",
        "stream stopped",
        "expired",
        "old",
        "moved",
        "new picks",
        "bad depth",
    ],
)
def test_motion_uses_fresh_geometry_while_segmentation_is_late(checked, change):
    from damascus.camera import Registration

    s, t, owner, held, _ = checked
    confirm(s, t, owner)
    held(2.0)
    rig = s.rig
    rig.state.update(
        enable_request={"id": t.ticket, "ok": True}, scan_index=0, scan_settled=False
    )
    rig.frame.stamp = time.perf_counter() - 0.252
    rig.camera.registration = Registration(
        time.perf_counter() - (0.251 if change == "old" else 0.04),
        t.generation,
        (False, True) if change == "new picks" else t.picks,
        {**t.projection, "eye": np.add(t.projection["eye"], 0.02)}
        if change == "moved"
        else t.projection,
        6 if change == "bad depth" else 1,
    )
    if change in ("aligning", "stream stopped", "expired"):
        from dataclasses import replace

        rig.frame.stamp = time.perf_counter() - (0.52 if change == "expired" else 0.257)
        rig.camera.registration = replace(
            rig.camera.registration, stamp=rig.frame.stamp
        )
        rig.camera.incoming = SimpleNamespace(
            arrived=time.perf_counter()
            - (0.14 if change == "stream stopped" else 0.025)
        )
    if change in ("fresh", "aligning"):
        held(2.1, new=False)
        assert t.index == 0 and not t.readings and not t.since
        assert t.observation_log["registrationUpdates"] == 1
        rig.robot.refresh_scan.assert_called_once_with(t.ticket, 0)
    else:
        with pytest.raises(ValueError, match="fresh camera"):
            held(2.1, new=False)
        rig.robot.refresh_scan.assert_not_called()


@pytest.mark.parametrize(
    "case", ["recovery", "moving", "timeout", "heartbeat", "missing", "unaligned"]
)
def test_late_frame_only_waits_at_confirmed_stationary_waypoint(checked, case):
    s, t, owner, held, _ = checked
    confirm(s, t, owner)
    held(2.0)
    rig = s.rig
    rig.state.update(
        enable_request={"id": t.ticket, "ok": True}, scan_index=0, scan_settled=True
    )
    held(2.10)
    held(2.15)
    assert len(t.readings) == 1
    rig.frame.stamp -= 0.32
    if case == "moving":
        rig.state["scan_settled"] = False
        with pytest.raises(ValueError, match="fresh camera"):
            held(2.2, new=False)
        return
    frame = rig.frame
    if case == "missing":
        rig.frame = None
    if case == "unaligned":
        rig.frame.calibrated = False
    held(2.2, new=False)
    rig.frame = frame
    rig.frame.calibrated = True
    assert t.index == 0 and not t.readings
    rig.robot.refresh_scan.assert_called_with(t.ticket, 0)
    if case == "timeout":
        with pytest.raises(ValueError, match="fresh camera"):
            held(3.25, new=False)
    elif case == "heartbeat":
        s.now += 0.3
        with pytest.raises(ValueError, match="heartbeat"):
            t.tick(s)
    else:
        held(2.35)
        held(2.43)
        assert t.index == 0
        held(2.52)
        assert t.index == 1
        event = t.events[-1]["vision"]
        assert event["interruption"] and event["aligned"] and event["marker"]
        assert event.get("missingTicks", 0) == int(case == "missing")


def test_preview_recovers_when_frame_vanishes_during_planning(checked):
    s, t, _, _, fresh = checked
    frame = s.rig.frame

    async def run():
        s.rig.frame = None

        async def feed():
            await asyncio.sleep(0.035)
            s.rig.frame = frame
            fresh()

        task = asyncio.create_task(feed())
        assert await wait_for_layout(s, Event(), t, count=1) is t
        await task

    asyncio.run(run())
    s.rig.robot.begin_transfer.assert_not_called()
