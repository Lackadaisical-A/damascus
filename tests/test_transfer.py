"""Offline motor and session checks. Never open serial devices or CUDA."""

import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from damascus.encoder import EncoderModel
from damascus.policy import Observation
from damascus.session import Session
from damascus.transfer import Transfer, compile_route
from damascus.workspace import Workspace
from robot_control.joints import BODY, JOINTS
from robot_control.transfer import Route
from tests.test_pad_scan import P, fake_bus


def fixture():
    robot, arm, bus, timer = fake_bus()
    start = tuple(round(bus.position[k]) for k in JOINTS)
    bus.position.update(dict(zip(JOINTS, start, strict=True)))
    limits = tuple(arm.limits(n) for n in JOINTS)
    approach = (start[0] + 40, *start[1:])
    held = (*approach[:5], start[5] - 250)
    lift = (held[0], held[1] - 65, *held[2:])
    opened = (*lift[:5], start[5])
    route = Route(
        start,
        (("Approach", approach), ("Grip", held), ("Lift", lift), ("Release", opened)),
        limits,
    )
    return robot, arm, bus, timer, route


def test_worker_grips_only_at_rest_and_holds_all_on_interrupt():
    robot, arm, bus, timer, route = fixture()
    robot.begin_transfer("a", route)
    i = 0
    for _ in range(1100):
        before = bus.position.copy()
        timer.now += 0.01
        robot.cycle(arm, 0.01)
        state = robot.snapshot()
        assert state["scan_index"] == i
        if bus.position["gripper"] != before["gripper"]:
            assert i in (1, 3)
            assert all(bus.position[n] == before[n] for n in BODY)
        if state["scan_settled"]:
            assert tuple(bus.position[n] for n in JOINTS) == route.goals[i][1]
            i += 1
            if i == len(route.goals):
                break
        robot.refresh_scan("a", i)
    assert i == len(route.goals)
    robot.pause()
    robot.cycle(arm, 0.01)
    arm.hold_enabled.assert_called_once_with(body_only=False)
    assert all(bus.torque.values())
    with pytest.raises(ValueError):
        robot.refresh_scan("a", 0)


@pytest.mark.parametrize("fault", ["expired", "movement", "invalid", "cancel", "mixed"])
def test_reject_before_torque(fault):
    robot, arm, bus, timer, route = fixture()
    if fault == "invalid":
        route = replace(route, goals=(("Approach", (4096, *route.origin[1:])),))
    if fault == "mixed":
        route = replace(route, goals=(("Grip", route.goals[0][1]),))
    robot.begin_transfer("a", route)
    if fault == "expired":
        timer.now += 0.4
    if fault == "movement":
        bus.position[BODY[0]] += 13
    if fault == "cancel":
        robot.pause()
    robot.cycle(arm, 0.01)
    assert not bus.writes and not bus.torque
    arm.latch_and_enable.assert_not_called()
    arm.latch_gripper_and_enable.assert_not_called()


@pytest.mark.parametrize("fault", ["load", "torque", "timeout", "stall"])
def test_worker_stops_advancing_on_fault(fault):
    robot, arm, bus, timer, route = fixture()
    robot.begin_transfer("a", route)
    robot.cycle(arm, 0.01)
    if fault == "load":
        bus.load["gripper"] = 500
    if fault == "torque":
        bus.torque["gripper"] = 0
    if fault == "timeout":
        timer.now += 0.4
    if fault == "stall":
        # Freeze the encoder on a segment larger than the tracking tolerance.
        robot.scan.goals[0][BODY[0]] += 140
        robot.scan.delta[BODY[0]] += 140
        arm.move_raw.side_effect = None
    for _ in range(800):
        timer.now += 0.01
        robot.cycle(arm, 0.01)
        if robot.scan is None:
            break
        robot.refresh_scan("a", 0)
    assert not robot.scan and not robot.scan_permit
    arm.hold_enabled.assert_called_once_with(body_only=False)
    arm.move_gripper.assert_not_called()


def station():
    robot, _, bus, _, route = fixture()
    w = Workspace(height=180, model_offsets=(3.0, -2.0, 5.0, 60.0), encoder_id="0" * 64)
    limits = dict(zip(JOINTS, route.limits, strict=True))
    encoder = EncoderModel.create(
        robot.joint_mapping, limits, robot.config["raw_direction"], w
    )
    encoder = replace(encoder, offsets=w.model_offsets)
    q = robot.joint_mapping.urdf_angles(
        bus.position, limits, robot.config["raw_direction"]
    )
    pose = encoder.pose(
        [*np.rad2deg([q[n] for n in BODY]), 100 * (2430 - 1704) / (3231 - 1704)]
    )
    assert encoder.raw_pose(pose, limits["gripper"]) == route.origin
    stamp = time.perf_counter()
    obs = Observation(pose, np.zeros((2048, 3)), True, stamp)
    rig = Mock(online=True, encoder=encoder, pose=pose, grip_bounds=limits["gripper"])
    rig.camera.fixed = None
    rig.frame = SimpleNamespace(
        picks=(True, True),
        generation=0,
        projection=P,
        stamp=stamp,
        calibrated=True,
        color=np.empty((720, 1280, 3)),
        rms=1,
        lock_data=(1,),
        stable=True,
        cloud=obs.cloud,
    )
    rig.history = [(stamp - i / 50, pose, True) for i in range(10)]
    rig.observe.return_value = obs
    rig.poll.return_value = None
    rig.reset_detected = False
    rig.state = robot.snapshot()
    s = Session(rig, Mock(ready=True), Mock())
    s.workspace = w
    t = s.transfer = Transfer(s, obs)
    t.route = route
    return s, t


@pytest.mark.parametrize("fault", ["token", "clear", "sensor", "moved", "age", "voice"])
def test_session_does_not_start_after_scene_or_permission_change(fault):
    s, t = station()
    try:
        if fault == "age":
            t.created -= 120
        if fault == "sensor":
            s.rig.frame.stamp -= 1
        if fault == "voice":
            s.voice_state = "listening"
        if fault == "moved":
            s.rig.frame.cloud[:1024, 0] += 0.03
        s.command(
            "transfer_begin",
            owner=object(),
            token="bad" if fault == "token" else t.ticket,
            clear=fault != "clear",
        )
        assert s.phase == "idle" and s.notice
        s.rig.robot.begin_transfer.assert_not_called()
    finally:
        s.close()


@pytest.mark.parametrize(
    "fault", ["release", "no_watch", "stale_frame", "cancel", "start"]
)
def test_only_owner_can_keep_transfer_alive(fault):
    s, t = station()
    owner = object()
    try:
        args = {"owner": owner, "token": t.ticket}
        s.command("transfer_begin", **args, clear=True)
        assert s.phase == "transfer"
        s.tick(t.entered + 0.01)
        s.rig.robot.begin_transfer.assert_not_called()
        s.command("transfer_watch", owner=object(), token=t.ticket)
        assert t.watch == t.entered
        if fault == "release":
            s.command("transfer_end", **args)
        elif fault == "no_watch":
            s.tick(t.entered + 0.25)
        elif fault == "cancel":
            s.command("stop")
        elif fault == "stale_frame":
            s.rig.frame.stamp -= 1
            s.tick(t.entered + 0.02)
        else:
            t.entered -= 2.1
            s.command("transfer_watch", **args)
            s.tick(t.watch + 0.01)
            s.rig.robot.begin_transfer.assert_called_once_with(t.ticket, t.route)
            s.command("transfer_end", **args)
        if fault != "start":
            s.rig.robot.begin_transfer.assert_not_called()
        assert s.phase in ("error", "stopped") and s.transfer is None
        s.rig.stop.assert_called()
    finally:
        s.close()


def test_plan_checks_lift_and_live_alignment_before_any_enable():
    s, t = station()
    try:
        # Two synthetic tabletop surfaces and one open-close-open example.
        rng = np.random.default_rng(12)
        bottle = rng.uniform(
            [0.306, -0.088, -0.178], [0.335, -0.048, -0.127], size=(1024, 3)
        )
        tray = rng.uniform([0.32, 0.08, -0.174], [0.415, 0.21, -0.132], size=(1024, 3))
        points = np.vstack([bottle, tray])
        pick = [15, 97, -3, -60, 90, 20]
        destination = [-22, 86, -8, -62, 90, 20]
        lifted = [15, 52, 41, -66, 90, 50]
        positions = [
            lifted,
            [*pick[:5], 50],
            *np.linspace(pick, destination, 8).tolist(),
            [*destination[:5], 50],
        ]
        samples = [
            Observation(q, points, q[5] > 35, i / 10) for i, q in enumerate(positions)
        ]
        prediction = {
            "start": lifted,
            "reason": "over_tray",
            "picked": True,
            "misses": 0,
            "frames": [
                {
                    "pose": q,
                    "reachable": True,
                    "opened": q[5] > 35,
                    "holding": q[5] <= 35,
                }
                for q in positions
            ],
        }

        def build(result, observation):
            return compile_route(
                result, samples, observation, t.workspace, t.encoder, t.grip_bounds
            )

        route, preview = build(prediction, samples[0])
        assert preview["clearanceMm"] >= 18
        names = [a for a, _ in route.goals]
        assert (
            names.index("Grip")
            < names.index("Lift")
            < names.index("Carry")
            < names.index("Release")
        )
        assert any(x["holding"] for x in preview["frames"])
        with pytest.raises(ValueError, match="successful"):
            build({**prediction, "misses": 1}, samples[0])
        with pytest.raises(ValueError, match="positions"):
            build(prediction, replace(samples[0], cloud=points + [0.1, 0, 0]))
        s.rig.robot.begin_transfer.assert_not_called()
    finally:
        s.close()
