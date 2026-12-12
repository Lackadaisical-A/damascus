"""No hardware. Exercise a full fixed route through the serial owner and Session."""

import math
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bno085_reader.joystick_calibration import JoystickCalibration
from damascus import pad_detector, pad_scan, session
from damascus.pad_detector import heatmap, project
from damascus.policy import tool
from damascus.scan_fit import adjust, path_check, solve
from damascus.workspace import Workspace
from robot_control.arm import BODY
from robot_control.pose_scan import POSES
from robot_control.urdf_mapping import TICKS_PER_DEGREE
from robot_control.tuning import response_profile, tuning_values
from robot_control.wearable import WearableRobot, bounded_targets

W = Workspace(184.15, 130, -272.2, 0, 75, 0, 172.7, "paper")
P = {
    "eye": [0.257, 0.589, 0.398],
    "rays": [[-1.695, 0.288, 0.399], [0.766, 0.716, -1.348], [0.086, -0.709, -0.423]],
}
START = (14, -36, 19, 62, 32)


def fake_bus(start=START):
    timer = SimpleNamespace(now=10.0)
    robot = WearableRobot(
        "fake", JoystickCalibration(), clock=lambda: timer.now, timer=lambda: timer.now
    )
    limits = {n: (600, 3500) for n in BODY}
    limits["wrist_roll"] = (0, 4095)
    raw = robot.joint_mapping.raw_targets(
        dict(zip(BODY, map(math.radians, start))), limits, robot.config["raw_direction"]
    )
    bus = SimpleNamespace(
        position={**raw, "gripper": 2000}, load={}, torque={}, writes=[], holds=0
    )
    arm = Mock()

    def read(key, joints, **kwargs):
        source = {
            "Present_Position": bus.position,
            "Present_Load": bus.load,
            "Torque_Enable": bus.torque,
        }[key]
        return {n: source.get(n, 0) for n in joints}

    def latch(values):
        assert values == {n: bus.position[n] for n in BODY}
        bus.torque.update(dict.fromkeys(BODY, 1))

    def move(values):
        assert set(values) == set(BODY)
        bus.writes.append(values.copy())
        bus.position.update({n: round(v) for n, v in values.items()})

    arm.limits.side_effect = limits.__getitem__
    arm.positions.side_effect = lambda: {n: bus.position[n] for n in BODY}
    arm.bus.sync_read.side_effect = read
    arm.latch_and_enable.side_effect = latch
    arm.move_raw.side_effect = move
    robot.cycle(arm, 0.01)
    return robot, arm, bus, timer


def test_paul_fast_is_separate_from_scan():
    robot, arm, bus, timer = fake_bus()
    assert tuning_values(robot.config) == response_profile(4)
    assert robot.claw.speed == 2 and robot.claw.max_lead == 0.2
    assert robot.config["load_stops_enabled"]
    previous = dict.fromkeys(BODY, 2000)
    target = bounded_targets(
        dict.fromkeys(BODY, 3000),
        previous,
        previous,
        dict.fromkeys(BODY, (0, 4095)),
        0.01,
        robot.config,
    )
    assert all(
        (v - 2000) / TICKS_PER_DEGREE == pytest.approx(2.4) for v in target.values()
    )
    robot.begin_scan("t", START)
    robot.cycle(arm, 0.01)
    assert robot.scan.speed == 12


def test_detector_reference():
    a = np.zeros((2, 96, 96), bool)
    a[1, 30:70, 30:65] = True
    h = heatmap(a)
    assert h[0].max() == pytest.approx(-7.3466, abs=0.002)
    assert h[1].max() == pytest.approx(0.16597, abs=0.002)
    assert h[1, 12, 10] == pytest.approx(-3.4354, abs=0.002)


def test_path_check_and_wrist():
    path, gap = path_check(START, W, P)
    assert len(path) == 13 and gap >= 90
    a, b = POSES[5][1], POSES[6][1]
    assert a[:4] == b[:4] and b[-1] - a[-1] == -90
    assert tool(b)[2, 0] < -0.72
    assert all(-35 <= pose[4] <= 55 for _, pose in POSES)
    assert all(tool(pose)[2, 0] < 0 for _, pose in POSES[6:9])
    with pytest.raises(ValueError, match="clearance"):
        path_check(START, Workspace(), P)
    with pytest.raises(ValueError):
        path_check([0, 62, 10, 60, 0], W, P)
    with pytest.raises(ValueError):
        path_check(START, W, {**P, "eye": [0, 0, -1]})


@pytest.mark.parametrize("roll", [105.3, 55, 0, -35, -37])
def test_recheck_from_paused_roll(roll):
    path, gap = path_check((14.4, 64.1, -36.2, -12.9, roll), W, P)
    assert len(path) == 13 and gap >= 65
    with pytest.raises(ValueError):
        path_check((0, 64, 0, -13, 105), W, P)


def test_recheck_from_downward_return():
    # Actual stop on High right with a loaded shoulder.
    assert path_check((26.49, 59.76, -22.61, -7.79, -34.49), W, P)[1] >= 65
    for _, pose in POSES[7:]:
        assert path_check(pose, W, P)[1] >= 65
    with pytest.raises(ValueError):
        path_check((15, 63, -38, -13, -45), W, P)


def test_pad_depth_guides_crop_and_rejects_distractors(monkeypatch):
    pose = POSES[7][1]
    tcp = tool(pose)
    pad, z = project(P, tcp[:3, 3])
    frame = SimpleNamespace(
        projection=P,
        color=np.zeros((720, 1280, 3), np.uint8),
        images=SimpleNamespace(depth=np.full((720, 1280), z + 0.25, dtype="f")),
    )
    assert "outside" in pad_detector.locate_pad(frame, pose)[1]
    x, y = np.round(pad + [30, 75]).astype(int)
    window = np.s_[y - 20 : y + 21, x - 20 : x + 21]
    frame.color[window] = [65, 45, 160]
    assert "depth" in pad_detector.locate_pad(frame, pose)[1]
    frame.images.depth[window] = z

    def centroid(masks):
        return np.array(
            [pad_detector.X[masks[0]].mean(), pad_detector.Y[masks[0]].mean()]
        )

    monkeypatch.setattr(pad_detector, "candidate", centroid)
    point = pad_detector.detect_pad(frame, pose)
    assert np.linalg.norm(point - [x, y]) < 3
    frame.images.depth[y - 10 : y + 11, x - 10 : x + 11] = 0
    assert pad_detector.detect_pad(frame, pose) is None


@pytest.mark.parametrize("jam", [False, True])
def test_encoder_progress_under_load(jam):
    robot, arm, bus, timer = fake_bus()
    robot.begin_scan("t", START)
    robot.cycle(arm, 0.01)
    initial = bus.position["shoulder_lift"]
    # A loaded shoulder trailing by 3.6 degrees used to freeze all axes.
    for _ in range(700):
        timer.now += 0.02
        robot.refresh_scan("t", 0)
        robot.cycle(arm, 0.02)
        if robot.scan is None or robot.scan.settled:
            break
        bus.position["shoulder_lift"] = (
            initial
            if jam
            else round(
                max(initial, bus.writes[-1]["shoulder_lift"] - 3.6 * TICKS_PER_DEGREE)
            )
        )
    if jam:
        assert robot.scan is None
        assert "Front stalled. shoulder_lift" in robot.snapshot()["message"]
        with pytest.raises(ValueError, match="Front stalled"):
            robot.refresh_scan("t", 0)
        arm.hold_enabled.assert_called_once_with(body_only=True)
    else:
        assert robot.scan and robot.scan.settled


def test_stop_off_cancels_scan_and_verifies_torque():
    robot, arm, bus, timer = fake_bus()
    robot.begin_scan("t", START)
    robot.cycle(arm, 0.01)
    arm.release_for_teaching.return_value = dict.fromkeys(bus.position, 0)
    robot.pause("Operator stop", release=True)
    robot.cycle(arm, 0.01)
    assert robot.scan is None and not robot.enabled
    arm.release_for_teaching.assert_called_once()
    assert not any(robot.snapshot()["torque"].values())
    arm.move_raw.assert_not_called()
    robot.pause("Old stop", release=True)
    timer.now += 0.65
    robot.cycle(arm, 0.01)
    arm.release_for_teaching.assert_called_once()


@pytest.mark.parametrize("verified", [True, False])
def test_console_torque_off_requires_fresh_readback(verified):
    rig = Mock(online=True)
    rig.state = {"torque": dict.fromkeys((*BODY, "gripper"), 0), "sample_time": 0}
    s = session.Session(rig, Mock(), Mock())
    s.phase = "pad_scan"
    s.command("stop_off")
    rig.stop.assert_called_once_with(release=True)
    assert s.checking_off and s.pad_scan is None
    s.tick(s.entered + 0.1)
    assert s.checking_off  # Ignore old zeros from before Stop.
    rig.state["sample_time"] = s.off_requested_at + 0.05
    rig.state["torque"]["wrist_roll"] = int(not verified)
    s.tick(s.entered + 1.1)
    assert not s.checking_off
    assert s.phase == ("stopped" if verified else "error")
    assert ("all six" if verified else "unverified") in s.message
    s.close()


def test_full_rescan_from_roll_with_sag():
    start = (14.34, 65.61, -35.88, -12.86, 105.11)
    robot, arm, bus, timer = fake_bus(start)
    robot.begin_scan("t", start)
    robot.cycle(arm, 0.01)
    index = 0
    for _ in range(4000):
        timer.now += 0.02
        robot.refresh_scan("t", index)
        robot.cycle(arm, 0.02)
        assert robot.scan is not None, robot.snapshot()["message"]
        if index == 6:  # Stationary shoulder sags while only the wrist rolls.
            bus.position["shoulder_lift"] -= round(3.6 * TICKS_PER_DEGREE)
        if robot.scan.settled:
            index += 1
            if index == len(POSES):
                break
    assert index == 13
    arm.release_for_teaching.assert_not_called()


def test_fit_rejects_outliers_and_weak_geometry():
    obs = [
        (pose, project(P, adjust(tool(pose)[:3, 3], W, [12, -9, 3]))[0])
        for _, pose in POSES
    ]
    obs[6][1][:] += 60
    proposal, report = solve(obs, W, P)
    assert report["used"] == 12 and report["held"] < 1
    assert proposal.forward == 142 and proposal.right == -281.2
    assert proposal.yaw == 175.7 and proposal.height == W.height
    with pytest.raises(ValueError):
        solve(obs[:6], W, P)
    with pytest.raises(ValueError):
        solve([obs[0]] * 9, W, P)
    for i in [0, 1, 2, 4]:
        obs[i][1][:] += [65, -50]
    with pytest.raises(ValueError):
        solve(obs, W, P)


@pytest.mark.parametrize(
    "fault", ["pause", "stale", "load", "torque", "lag", "skip", "freeze"]
)
def test_stops(fault):
    robot, arm, bus, timer = fake_bus()
    robot.begin_scan("t", START)
    robot.cycle(arm, 0.01)
    arm.latch_and_enable.assert_called_once()
    for _ in range(14):
        timer.now += 0.01
        robot.refresh_scan("t", 0)
        robot.cycle(arm, 0.01)
    count = len(bus.writes)
    if fault == "pause":
        robot.pause()
    if fault == "stale":
        timer.now += 0.33
    if fault == "load":
        bus.load["shoulder_lift"] = 601
    if fault == "torque":
        bus.torque["elbow_flex"] = 0
    if fault == "lag":
        bus.position["wrist_roll"] += 120
    if fault == "skip":
        robot.refresh_scan("t", 2)
    robot.cycle(arm, 0.2 if fault == "freeze" else 0.01)
    robot.cycle(arm, 0.01)
    assert robot.scan is None and len(bus.writes) == count
    arm.hold_enabled.assert_called_once_with(body_only=True)
    arm.move_gripper.assert_not_called()
    arm.release_for_teaching.assert_not_called()


def test_no_enable_after_cancel_or_drift():
    robot, arm, bus, _ = fake_bus()
    robot.begin_scan("t", START)
    robot.pause()
    robot.cycle(arm, 0.01)
    arm.latch_and_enable.assert_not_called()
    robot.begin_scan("t2", START)
    bus.position["elbow_flex"] += 55
    robot.cycle(arm, 0.01)
    arm.latch_and_enable.assert_not_called()


@pytest.mark.parametrize(
    "interruption", [None, "camera", "watch", "stop", "marker", "shift"]
)
def test_supervised_route(monkeypatch, tmp_path, interruption):
    robot, arm, bus, timer = fake_bus()
    frame = SimpleNamespace(
        stamp=timer.now,
        calibrated=True,
        color=SimpleNamespace(shape=(720, 1280, 3)),
        projection=P,
        generation=1,
        lock_data=(1,),
        rms=2.0,
    )
    rig = SimpleNamespace(
        online=True,
        robot=robot,
        camera=Mock(fixed=None),
        frame=frame,
        reset_detected=False,
        stop=lambda: robot.pause(),
        history=deque(maxlen=60),
        close=Mock(),
    )
    clock = SimpleNamespace(monotonic=lambda: timer.now, perf_counter=lambda: timer.now)
    monkeypatch.setattr(pad_scan, "time", clock)
    monkeypatch.setattr(pad_scan, "BASE", tmp_path)
    monkeypatch.setattr(session, "time", clock)
    monkeypatch.setattr(session.Workspace, "load_pair", lambda: (W, None))

    def sample(frame, pose):
        return project(P, adjust(tool(pose)[:3, 3], W, [15, -11, 2]))[0], "Pad found"

    monkeypatch.setattr(pad_scan, "locate_pad", sample)

    def poll():
        rig.state = robot.snapshot()
        rig.pose = [rig.state["matching"][n]["actual_deg"] for n in BODY] + [42.0]
        rig.history.append((timer.now, rig.pose, True))
        frame.stamp = timer.now

    rig.poll = poll

    def submit(f, *args):
        job = Future()
        job.set_result(f(*args))
        return job

    s = session.Session(rig, Mock(), Mock())
    monkeypatch.setattr(s.pool, "submit", submit)
    for _ in range(30):
        timer.now += 0.02
        s.tick(timer.now)
    s.command("scan_plan", owner="one")
    assert s.pad_scan and s.pad_scan.data["state"] == "ready", s.notice
    for _ in range(16):
        timer.now += 0.02
        s.tick(timer.now)
    assert s.pad_scan.data["probe"]["point"]
    assert s.pad_scan.data["accepted"] == 0
    arm.latch_and_enable.assert_not_called()
    arm.move_raw.assert_not_called()
    for args in [{"owner": "two", "clear": True}, {"owner": "one", "clear": False}]:
        s.command("scan_begin", **args)
        assert s.phase == "idle"
    s.command("scan_begin", owner="one", clear=True)
    assert s.phase == "pad_scan"
    entered = timer.now
    for i in range(5400):
        timer.now += 0.02
        if interruption != "watch":
            s.pad_scan.watch = timer.now
        if i == 30 and interruption:
            if interruption == "camera":
                frame.calibrated = False
            elif interruption == "marker":
                frame.projection = {**P, "eye": [0.12, 0.2, 0.4]}
            elif interruption == "shift":
                bus.position["shoulder_pan"] += 60
            elif interruption == "stop":
                s.command("stop")
        robot.cycle(arm, 0.02)
        s.tick(timer.now)
        if timer.now - entered < 5:
            arm.latch_and_enable.assert_not_called()
        if s.phase != "pad_scan":
            break
    robot.cycle(arm, 0.02)
    if interruption:
        assert s.phase in {"stopped", "error"} and s.pad_scan is None
        arm.latch_and_enable.assert_not_called()
        arm.move_raw.assert_not_called()
        s.close()
        return
    assert s.phase == "stopped", s.message
    assert s.pad_scan.data["accepted"] == 13, s.message
    assert len(s.pad_scan.data["checks"]) == 13
    assert all(
        c["hits"] == 3 and c["reason"] == "Confirmed" for c in s.pad_scan.data["checks"]
    )
    assert s.pad_scan.proposal.forward == pytest.approx(145, abs=0.1)
    assert s.workspace == W
    assert s.pad_scan.proposal.height == W.height
    assert robot.scan is None
    arm.hold_enabled.assert_called_once_with(body_only=True)
    arm.move_gripper.assert_not_called()
    assert all(
        abs(a[k] - b[k]) <= TICKS_PER_DEGREE * 12 * 0.02001
        for a, b in zip(bus.writes, bus.writes[1:])
        for k in BODY
    )
    assert 45 < timer.now - entered < 65
    poll()
    monkeypatch.setattr(session.Workspace, "save", Mock())
    s.command("scan_apply", owner="another")
    assert s.workspace == W
    s.command("scan_apply", owner="one")
    assert s.workspace.forward == pytest.approx(145, abs=0.1), s.notice
    assert s.workspace.height == W.height
    assert s.pad_scan is None
    s.close()
