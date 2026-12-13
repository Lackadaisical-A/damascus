"""No hardware. Exercise a full fixed route through the serial owner and Session."""

import json
import math
from dataclasses import asdict, replace
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bno085_reader.joystick_calibration import JoystickCalibration
from damascus import pad_detector, pad_scan, session, scan_tip
from damascus.pad_detector import heatmap, project
from damascus.policy import tool
from damascus.scan_fit import adjust, path_check, solve
from damascus.workspace import Workspace
from robot_control.arm import BODY
from robot_control.pose_scan import POSES
from robot_control.urdf_mapping import TICKS_PER_DEGREE
from robot_control.tuning import response_profile, tuning_values
from robot_control.wearable import WearableRobot, bounded_targets, load_config

W = Workspace(184.15, 130, -272.2, 0, 75, 0, 172.7, "paper")
P = {
    "eye": [0.257, 0.589, 0.398],
    "rays": [[-1.695, 0.288, 0.399], [0.766, 0.716, -1.348], [0.086, -0.709, -0.423]],
}
START = (14, -36, 19, 62, 32)


def fake_bus(start=START, **settings):
    timer = SimpleNamespace(now=10.0)
    robot = WearableRobot(
        "fake",
        JoystickCalibration(),
        clock=lambda: timer.now,
        timer=lambda: timer.now,
        config={**load_config(), **settings} if settings else None,
    )
    limits = {n: (600, 3500) for n in BODY}
    limits["wrist_roll"] = (0, 4095)
    limits["gripper"] = (1704, 3231)
    raw = robot.joint_mapping.raw_targets(
        dict(zip(BODY, map(math.radians, start))), limits, robot.config["raw_direction"]
    )
    bus = SimpleNamespace(
        position={**raw, "gripper": 2430}, load={}, torque={}, writes=[], holds=0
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
    arm.validate_gripper.side_effect = lambda: bus.position["gripper"]
    arm.latch_gripper_and_enable.side_effect = lambda position: bus.torque.update(
        gripper=1
    )
    arm.move_gripper.side_effect = lambda value: bus.position.update(
        gripper=round(value)
    )
    arm.positions.side_effect = lambda: {n: bus.position[n] for n in BODY}
    arm.bus.sync_read.side_effect = read
    arm.latch_and_enable.side_effect = latch
    arm.move_raw.side_effect = move
    robot.cycle(arm, 0.01)
    return robot, arm, bus, timer


def test_paul_direct_is_separate_from_scan():
    robot, arm, _, _ = fake_bus()
    assert tuning_values(robot.config) == response_profile(5)
    assert response_profile(5) == {**response_profile(4), "response_ms": 0}
    assert robot.config["alignment_deg_s"] == 90
    assert robot.claw.speed == 2 and robot.claw.max_lead == 0.2
    assert robot.config["load_stops_enabled"]
    assert robot.config["max_load"] == robot.config["gripper_max_load"] == 1000
    assert not robot.claw.auto_hold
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


@pytest.mark.parametrize("lag", [3.6, 4.2, 5.3, 5.8, None])
def test_encoder_progress_under_load(lag):
    robot, arm, bus, timer = fake_bus()
    robot.begin_scan("t", START)
    robot.cycle(arm, 0.01)
    initial = bus.position["shoulder_lift"]
    bus.load["shoulder_lift"] = 216
    for _ in range(900):
        timer.now += 0.02
        robot.refresh_scan("t", 0)
        robot.cycle(arm, 0.02)
        if robot.scan is None or robot.scan.settled:
            break
        bus.position["shoulder_lift"] = (
            initial
            if lag is None
            else round(
                max(initial, bus.writes[-1]["shoulder_lift"] - lag * TICKS_PER_DEGREE)
            )
        )
    if lag is None or lag > 5.5:
        assert robot.scan is None
        assert "Front stalled. shoulder_lift" in robot.snapshot()["message"]
        with pytest.raises(ValueError, match="Front stalled"):
            robot.refresh_scan("t", 0)
        arm.hold_enabled.assert_called_once_with(body_only=True)
    else:
        assert robot.scan and robot.scan.settled


@pytest.mark.parametrize(
    "fault", ["blocked", "overload", "lost", "stop", "watch", "obstruction"]
)
def test_empty_gripper_failure_prevents_body_motion(fault):
    robot, arm, bus, timer = fake_bus()
    robot.begin_scan("t", START, close_jaws=True)
    robot.cycle(arm, 0.01)
    arm.latch_gripper_and_enable.assert_called_once_with(2430)
    for i in range(90):
        timer.now += 0.01
        robot.refresh_scan("t", 0)
        if i == 3:
            if fault == "blocked" or fault == "obstruction":
                arm.move_gripper.side_effect = None
                if fault == "obstruction":
                    bus.load["gripper"] = 201
            elif fault == "overload":
                bus.load["gripper"] = 351
            elif fault == "lost":
                bus.torque["gripper"] = 0
            elif fault == "watch":
                timer.now += 0.4
            elif fault == "stop":
                robot.pause()
        robot.cycle(arm, 0.01)
        if robot.scan is None:
            break
    assert robot.scan is None
    arm.move_raw.assert_not_called()
    arm.hold_enabled.assert_called_once_with(body_only=False)
    arm.release_for_teaching.assert_not_called()
    if fault == "obstruction":
        assert i < 25


def test_empty_closure_stops_at_contact_and_monitors_gap():
    robot, arm, bus, timer = fake_bus()
    robot.begin_scan("t", START, close_jaws=True)
    robot.cycle(arm, 0.01)
    previous = bus.position["gripper"]
    for i in range(480):
        timer.now += 0.01
        robot.refresh_scan("t", 0)
        if previous <= 1742:
            arm.move_gripper.side_effect = None
            bus.load["gripper"] = 0 if robot.scan.grip.latched else 185
        robot.cycle(arm, 0.01)
        assert robot.scan, robot.snapshot()["message"]
        assert 0 <= previous - bus.position["gripper"] <= 3
        previous = bus.position["gripper"]
        if bus.writes:
            break
    assert bus.writes and 1738 <= previous <= 1742
    assert arm.move_gripper.call_args.args == (previous,)
    assert i > 240
    bus.position["gripper"] += 95
    robot.cycle(arm, 0.01)
    assert not robot.scan and "closed position" in robot.snapshot()["message"]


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
        if index == 7:
            bus.load["shoulder_lift"] = 216
            bus.position["shoulder_lift"] += round(4.2 * TICKS_PER_DEGREE)
        if robot.scan.settled:
            index += 1
            if index == len(POSES):
                break
    assert index == 13
    arm.release_for_teaching.assert_not_called()


def render_frame(pose, shift, roll=0, opening=0.8, yaw=0, seed=1):
    """Test from an independently rasterized RGB-D view with a known displacement."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(seed)
    mesh, n = scan_tip.geometry(opening)
    tcp = tool(pose)
    xyz = tcp[:3, 3] + shift
    rotation = (
        Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        @ tcp[:3, :3]
        @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
    )
    pixels, z = project(P, mesh @ rotation.T + xyz)
    u, v = np.rint(pixels).astype(int).T
    ok = (u >= 0) & (u < 1280) & (v >= 0) & (v < 720)
    depth = np.full((720, 1280), 1.5, dtype="f")
    color = np.zeros((720, 1280, 3), np.uint8)
    np.minimum.at(depth, (v[ok], u[ok]), z[ok])
    ok[n:] = False
    v, u, dist = v[ok], u[ok], z[ok]
    front = dist < depth[v, u] + 0.0001
    color[v[front], u[front]] = [56, 36, 175]
    depth[v, u] += rng.normal(0, 0.002, len(v))
    depth[v[::9], u[::9]] = 0.0
    return SimpleNamespace(
        color=color, images=SimpleNamespace(depth=depth), projection=P
    ), xyz


@pytest.mark.parametrize("index", [0, 3, 6, 7, 10])
def test_joined_tip_depth_registration(index):
    pose = (*POSES[index][1], 0.8)
    frame, xyz = render_frame(pose, [0.013, 0.025, -0.009], yaw=4)
    point, reason = scan_tip.measure_tip(frame, pose)
    assert point is not None, reason
    assert np.linalg.norm(point[2:] - xyz) < 0.009
    assert np.linalg.norm(project(P, xyz)[0] - point[:2]) < 5
    assert np.linalg.norm(point[2:] - tool(pose)[:3, 3]) > 0.018
    frame.images.depth[:] = 0
    assert scan_tip.measure_tip(frame, pose)[0] is None


def test_rendered_route_recovers_known_marker_error():
    observations = []
    for i, (_, angles) in enumerate(POSES):
        pose = (*angles, 0.85)
        tip = tool(pose)[:3, 3]
        shift = adjust(tip, W, [15, -11, 2]) - tip
        frame, _ = render_frame(pose, shift, opening=pose[-1], yaw=-2, seed=i)
        reading, reason = scan_tip.measure_tip(frame, pose)
        assert reading is not None, reason
        observations.append((pose, reading))
    proposed, report = solve(observations, W, P)
    assert report["used"] == 13 and report["heldMm"] < 3
    assert proposed.forward == pytest.approx(W.forward + 15, abs=2)
    assert proposed.right == pytest.approx(W.right - 11, abs=2)
    assert proposed.yaw == pytest.approx(W.yaw + 2, abs=0.5)


def test_table_route_and_guided_search_inside_measured_table():
    # Camera from the rejected carpet scan. Test projected tip, not just
    # the vertical projection on the table plane, which looks different.
    import cv2

    view = {
        "eye": [0.26383, 0.58376, 0.39989],
        "rays": [
            [-1.691, 0.28758, 0.38998],
            [0.77406, 0.71862, -1.3477],
            [0.09904, -0.70626, -0.43206],
        ],
    }
    table = np.array(
        [
            [225, 415],
            [268, 345],
            [330, 295],
            [455, 260],
            [525, 265],
            [601, 364],
            [655, 470],
            [650, 570],
            [404, 638],
            [260, 631],
            [215, 566],
        ],
        np.int32,
    )
    xyz = np.array([tool(q)[:3, 3] for _, q in POSES])
    assert (np.ptp(xyz, axis=0) > [0.14, 0.17, 0.09]).all()
    for delta in (0, [0.0167, 0.0228, -0.0335]):
        actual = xyz + delta
        footprint = actual.copy()
        footprint[:, 2] = W.z
        for uv in project(view, np.vstack([actual, footprint]))[0]:
            assert cv2.pointPolygonTest(table, tuple(uv), True) > 12
    assert path_check((26.49, 59.84, -22.44, -8.11, -34.49), W, view)[1] >= 120
    for _, q in POSES:
        assert path_check(q, W, view)[1] >= 110


def test_guided_search_still_needs_depth_and_recovers_from_a_bad_hint():
    pose = (*POSES[2][1], 0.8)
    shift = np.array([0.0167, 0.0228, -0.0335])
    frame, xyz = render_frame(pose, shift)
    for hint in [shift, -shift]:
        reading, reason = scan_tip.measure_tip(frame, pose, hint)
        assert reading is not None, reason
        assert np.linalg.norm(reading[2:] - xyz) < 0.008
    frame.images.depth[:] = 0
    assert scan_tip.measure_tip(frame, pose, shift)[0] is None


def test_reuse_only_closed_confirmed_matches_in_unchanged_workspace(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(pad_scan, "BASE", tmp_path)
    directory = tmp_path / ".runtime"
    directory.mkdir()
    path = directory / "pad-scan.local.json"
    pose = (*POSES[0][1], 0.91)
    delta = np.array([0.0167, 0.0228, -0.0335])
    xyz = tool(pose)[:3, 3] + delta
    point = np.r_[project(P, xyz)[0], xyz].tolist()
    record = dict(
        before=asdict(W),
        projection=P,
        measurements=[[pose, point]],
        results=dict(checks=[dict(reason="Confirmed", hits=4)]),
    )
    path.write_text(json.dumps(record))
    hint, count = pad_scan.previous_guide(W, P)
    assert count == 1 and np.allclose(hint, delta)
    assert pad_scan.previous_guide(replace(W, travel=4), P) is None
    assert pad_scan.previous_guide(W, {**P, "eye": [0.265, 0.584, 0.39]}) is None
    assert (
        pad_scan.previous_guide(W, {**P, "rays": np.asarray(P["rays"]) * 1.06}) is None
    )
    assert pad_scan.search_offset([((*pose[:5], 46), point)]) is None
    assert pad_scan.search_offset([(pose, [0, 0, 0, 0, 0])]) is None
    other = [*point[:2], *(xyz + [0.03, -0.055, 0.040])]
    offset, count = pad_scan.search_offset(
        [(pose, point), (pose, other), (pose, point)]
    )
    assert np.allclose(offset, delta) and count == 2
    record["results"]["checks"][0]["hits"] = 1
    path.write_text(json.dumps(record))
    assert pad_scan.previous_guide(W, P) is None
    path.write_text("{")
    assert pad_scan.previous_guide(W, P) is None


def test_metric_cross_validation_checks_depth_even_if_pixels_match():
    obs = []
    for _, pose in POSES:
        xyz = adjust(tool(pose)[:3, 3], W, [12, -9, 3])
        obs.append((pose, np.r_[project(P, xyz)[0], xyz]))
    obs[6][1][2:] += 0.055
    proposal, report = solve(obs, W, P)
    assert proposal.yaw == 175.7 and report["used"] == 12 and report["beforeMm"] > 10
    assert report["heldMm"] == 0 and report["afterMm"] == 0
    for _, reading in obs:
        reading[-1] -= 0.045
    with pytest.raises(ValueError, match="45 mm below"):
        solve(obs, W, P)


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
    "interruption", [None, "camera", "watch", "stop", "marker", "shift", "midscan"]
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

    offsets = []

    def sample(frame, pose, offset):
        offsets.append(offset)
        xyz = adjust(tool(pose)[:3, 3], W, [15, -11, 2])
        return np.r_[project(P, xyz)[0], xyz], "Gripper matched"

    monkeypatch.setattr(pad_scan, "measure_tip", sample)

    def poll():
        rig.state = robot.snapshot()
        rig.pose = [rig.state["matching"][n]["actual_deg"] for n in BODY] + [
            100 * (bus.position["gripper"] - 1704) / 1527
        ]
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
    for args in [
        {"owner": "two", "clear": True, "closeJaws": True},
        {"owner": "one", "clear": False, "closeJaws": True},
        {"owner": "one", "clear": True},
    ]:
        s.command("scan_begin", **args)
        assert s.phase == "idle"
    s.command("scan_begin", owner="one", clear=True, closeJaws=True)
    assert s.phase == "pad_scan"
    entered = timer.now
    for i in range(5400):
        timer.now += 0.02
        if interruption != "watch":
            s.pad_scan.watch = timer.now
        if interruption == "midscan" and len(s.pad_scan.matches) == 2:
            bus.load["shoulder_lift"] = 610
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
            arm.latch_gripper_and_enable.assert_not_called()
        if s.phase != "pad_scan":
            break
    robot.cycle(arm, 0.02)
    if interruption == "midscan":
        assert s.phase == "error" and s.pad_scan is None
        report = json.loads(
            (tmp_path / ".runtime" / "pad-scan-partial.local.json").read_text(
                encoding="utf-8"
            )
        )
        assert len(report["measurements"]) == 2
        assert "shoulder_lift" in report["interruption"]
        assert not (tmp_path / ".runtime" / "pad-scan.local.json").exists()
        s.close()
        return
    if interruption:
        assert s.phase in {"stopped", "error"} and s.pad_scan is None
        arm.latch_and_enable.assert_not_called()
        arm.move_raw.assert_not_called()
        s.close()
        return
    assert s.phase == "stopped", s.message
    assert s.pad_scan.data["accepted"] == 13, s.message
    assert offsets[0] is None and offsets[-1] is not None
    assert s.pad_scan.data["guide"]["count"] == 13
    assert not s.pad_scan.data["guide"]["previous"]
    assert "residualMm" not in s.pad_scan.data["checks"][0]
    assert s.pad_scan.data["checks"][1]["residualMm"] < 5
    assert len(s.pad_scan.data["checks"]) == 13
    assert s.pad_scan.data["report"]["heldMm"] < 1
    assert all(c["gapMm"] > 0 for c in s.pad_scan.data["checks"])
    assert all(len(p) == 2 for p in s.pad_scan.data["observations"])
    assert all(
        c["hits"] == 3 and c["reason"] == "Confirmed" for c in s.pad_scan.data["checks"]
    )
    assert s.pad_scan.proposal.forward == pytest.approx(145, abs=0.1)
    assert s.workspace == W
    assert s.pad_scan.proposal.height == W.height
    assert robot.scan is None
    arm.hold_enabled.assert_called_once_with(body_only=False)
    arm.latch_gripper_and_enable.assert_called_once_with(2430)
    assert 1704 <= bus.position["gripper"] <= 1720
    assert all(
        abs(a[k] - b[k]) <= TICKS_PER_DEGREE * 12 * 0.02001
        for a, b in zip(bus.writes, bus.writes[1:])
        for k in BODY
    )
    assert 45 < timer.now - entered < 69
    poll()
    monkeypatch.setattr(session.Workspace, "save", Mock())
    s.command("scan_apply", owner="another")
    assert s.workspace == W
    s.command("scan_apply", owner="one")
    assert s.workspace.forward == pytest.approx(145, abs=0.1), s.notice
    assert s.workspace.height == W.height
    assert s.pad_scan is None
    s.close()
