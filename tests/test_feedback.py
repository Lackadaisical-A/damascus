"""Closed-loop bottle checks, using synthetic RGB-D and the fake serial bus."""

import asyncio
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from damascus.bottle import Bottle, centered_pick, check_contacts, pads
from damascus.camera import base_projection
from damascus.feedback import BottleCarry, Reading, inspect, without_jaws
from damascus.library_api import settle_bottle
from damascus.pad_detector import project
from damascus.policy import Observation, Policy, tool
from damascus.scan_tip import geometry
from damascus.transfer import START_FRAMES, measured_start
from damascus.transfer_plan import solve, steer
from tests.test_transfer import fixture, station

FLOOR = -0.18338
POSE = [15.94, 98, -13.9, -48.2, 91.27, 18.47]
AXIS = pads(POSE).mean(0)[:2]


def wall(center=AXIS):
    theta, z = np.meshgrid(np.linspace(0.14, 3, 48), np.linspace(0.006, 0.055, 22))
    return np.stack(
        [
            center[0] + 0.017 * np.cos(theta),
            center[1] + 0.017 * np.sin(theta),
            FLOOR + z,
        ],
        axis=-1,
    ).reshape(-1, 3)


def start_views():
    # A partly visible, noisy curved wall. Each exposure sees a different arc.
    rng = np.random.default_rng(31)
    views = []
    for i in range(START_FRAMES):
        arc = wall().reshape(22, 48, 3)[:, i + 3 : i + 37].reshape(-1, 3)
        part = arc[rng.integers(len(arc), size=1024)] + rng.normal(0, 0.0009, (1024, 3))
        tray = np.full((1024, 3), i * 0.0001)
        cloud = np.vstack([part, tray]).astype("f")
        views.append(Observation([*POSE[:5], 50], cloud, True, i * 0.08))
    return views


def test_start_pools_only_measured_wall_pixels_and_preserves_latest_tray():
    views = start_views()
    start = measured_start(views)
    bottle = Bottle.fit(start.cloud[:1024], FLOOR)
    np.testing.assert_allclose(bottle.center, AXIS, atol=0.002)
    assert abs(bottle.radius - 0.017) < 0.002
    assert start.stamp == views[-1].stamp
    np.testing.assert_array_equal(start.cloud[1024:], views[-1].cloud[1024:])
    assert not np.array_equal(start.cloud[:1024], views[-1].cloud[:1024])
    check_contacts(bottle, POSE, FLOOR)


@pytest.mark.parametrize("fault", ["repeat", "old", "estimated", "part", "tray", "arm"])
def test_never_blend_motion_or_estimates_into_start(fault):
    views = start_views()
    if fault == "repeat":
        views[4] = views[3]
    elif fault == "old":
        views[0].stamp -= 2
    elif fault == "estimated":
        views[3].estimated = True
    elif fault == "arm":
        views[4].pose[1] += 2
    elif fault == "part":
        views[4].cloud[:1024, 0] += 0.02
    else:
        views[4].cloud[1024:, 1] += 0.02
    with pytest.raises(ValueError):
        measured_start(views)


def test_physical_start_waits_for_distinct_frames_and_checks_each(monkeypatch):
    views = start_views()
    s, t = station()
    try:
        t.start = views[0]
        t.check_start = Mock(side_effect=views[1:])
        request = Mock(is_disconnected=AsyncMock(return_value=False))
        frames = iter(v.stamp for v in views for _ in range(2))

        async def update(delay):
            # A busy Windows loop may return immediately below this resolution.
            assert delay > 0.015625
            s.rig.frame.stamp = next(frames)

        monkeypatch.setattr(asyncio, "sleep", update)
        asyncio.run(settle_bottle(request, s, t, Event()))
        request.is_disconnected.assert_awaited_once()
        assert t.check_start.call_count == START_FRAMES - 1
        assert t.start.stamp == views[-1].stamp
        s.rig.robot.begin_transfer.assert_not_called()
    finally:
        s.close()


def view(pose, where):
    # Synthetic calibrated camera, facing the visible half of the cylinder.
    eye = np.array([0.3, 0.55, 0.4])
    forward = np.r_[AXIS, FLOOR] - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    mat = np.eye(4)
    mat[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    mat[:3, 3] = eye
    proj = base_projection(
        mat, np.array([[840, 0, 640], [0, 840, 360], [0, 0, 1]]), 1280, 720
    )
    img = np.zeros((720, 1280, 3), np.uint8)
    depth = np.zeros((720, 1280), np.float32)

    def paint(pts, color):
        uv, z = project(proj, pts)
        x, y = np.rint(uv).astype(int).T
        order = np.argsort(-z)
        x, y, z = x[order], y[order], z[order]
        good = (depth[y, x] == 0) | (depth[y, x] > z)
        depth[y[good], x[good]] = z[good]
        img[y[good], x[good]] = color

    x, y = np.meshgrid(np.linspace(0.34, 0.41, 22), np.linspace(0.07, 0.18, 36))
    tray = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, FLOOR + 0.018)))
    paint(tray, (30, 30, 30))
    if where in ("miss", "both"):
        paint(wall(), (190, 190, 190))
    if where in ("lifted", "both"):
        paint(wall() + pads(pose).mean(0) - pads(POSE).mean(0), (190, 190, 190))
    j, _ = geometry(pose[5])
    t = tool(pose)
    paint(j @ t[:3, :3].T + t[:3, 3], (28, 42, 151))
    # Deliberately allow the classifier to mistake red fingers for the part.
    model = SimpleNamespace(mask=lambda color: color[:, :, 2] > 100)
    frame = SimpleNamespace(
        color=img,
        images=SimpleNamespace(depth=depth),
        projection=proj,
        stamp=3,
        picks=(SimpleNamespace(model=model), True),
    )
    return frame, tray


@pytest.mark.parametrize("where", ["miss", "lifted", "both", "empty"])
def test_lift_needs_positive_measured_evidence(where):
    grip = tool(POSE)
    q = solve(grip[:3, 3] + [0, 0, 0.085], grip[:3, :3], POSE[:5])
    pose = [*q, POSE[5]]
    frame, tray = view(pose, where)
    original = frame.images.depth.copy()
    # An unrelated tracker result and prediction must never certify a lift.
    frame.estimate = frame.cloud = np.vstack([wall() + [0, 0, 0.085], tray])
    clean = without_jaws(frame.images.depth, frame.projection, tool(pose), pose[5])
    assert np.count_nonzero(clean) < np.count_nonzero(original)
    np.testing.assert_array_equal(original, frame.images.depth)
    args = (frame, pose, Bottle.fit(wall(), FLOOR), FLOOR, tray, pads(POSE).mean(0))
    if where in ("both", "empty"):
        with pytest.raises(ValueError):
            inspect(*args)
    else:
        reading = inspect(*args)
        assert reading.kind == where
        assert reading.observation.cloud.shape == (2048, 3)
        assert not reading.observation.estimated
        assert not reading.observation.opened
        frame.images.depth.fill(0)
        with pytest.raises(ValueError, match="Tray"):
            inspect(*args)


def test_bottle_follows_verified_grasp_without_any_more_color_masks():
    grip = tool(POSE)
    origin = pads(POSE).mean(0)
    bottle = Bottle.fit(wall(), FLOOR)

    def raised(height):
        return [*solve(grip[:3, 3] + [0, 0, height], grip[:3, :3], POSE[:5]), POSE[5]]

    pose = raised(0.085)
    frame, tray = view(pose, "lifted")
    reading = inspect(frame, pose, bottle, FLOOR, tray, origin)
    for invalid in (
        replace(reading, kind="miss"),
        replace(reading, observation=replace(reading.observation, estimated=True)),
    ):
        with pytest.raises(ValueError, match="measured bottle"):
            BottleCarry.attach(invalid, bottle, FLOOR, origin)
    carry = BottleCarry.attach(reading, bottle, FLOOR, origin)
    q = raised(0.10)
    current, tray = view(q, "lifted")
    current.picks = None
    current.color.fill(0)
    result = carry.inspect(current, q, tray)
    assert result.kind == "lifted" and not result.observation.estimated
    assert result.observation.stamp == current.stamp
    np.testing.assert_allclose(result.center, pads(q).mean(0)[:2], atol=0.004)
    # Only new depth points are valid policy evidence. Neither a position
    # estimate nor even a perfectly rendered gripper may replace the part.
    points = result.observation.cloud[:1024]
    uv, z = project(current.projection, points)
    x, y = np.rint(uv).astype(int).T
    np.testing.assert_allclose(z, current.images.depth[y, x], atol=1e-6)
    empty, tray = view(q, "empty")
    with pytest.raises(ValueError):
        carry.inspect(empty, q, tray)
    with pytest.raises(ValueError, match="Tray"):
        carry.inspect(current, q, tray + [0.12, 0, 0])


def test_wall_and_pads_not_the_box():
    bottle = Bottle.fit(wall(), FLOOR)
    np.testing.assert_allclose(bottle.center, AXIS, atol=0.001)
    check_contacts(bottle, POSE, FLOOR)
    short = [14.8, 98, -2.5, -60, 90, 18.47]
    with pytest.raises(ValueError, match="straddle"):
        check_contacts(bottle, short, FLOOR)
    t = tool(short)
    q, xyz = centered_pick(
        bottle, t[:3, 3], t[:3, :3], short[:5], short[5], FLOOR, solve
    )
    assert xyz[0] > t[0, 3] + 0.015 and xyz[2] == t[2, 3]
    np.testing.assert_allclose(pads([*q, short[5]]).mean(0)[:2], AXIS, atol=0.001)
    for bad in (wall()[:2], np.tile(wall()[8], (512, 1)), wall() + [0, 0, 0.08]):
        with pytest.raises(ValueError):
            Bottle.fit(bad, FLOOR)


def test_horizon_uses_measured_cloud_and_no_simulation():
    from damascus.simulation import observe

    demo = [observe(i / 10) for i in range(96)]
    obs = demo[50]
    worker = Policy()
    worker.ready = True
    worker.proc = Mock()
    worker._query = Mock(return_value={"grips": [0], "targets": [tool(obs.pose)]})
    assert worker.horizon(demo, obs, Event())["grips"] == [0]
    fields = worker._query.call_args.args[0]
    assert fields["scene"] is obs.cloud and fields["open"] == 0
    np.testing.assert_allclose(fields["start"], tool(obs.pose))
    with pytest.raises(ValueError):
        worker.horizon(demo, replace(obs, estimated=True), Event())
    cancel = Event()
    cancel.set()
    with pytest.raises(ValueError):
        worker.horizon(demo, obs, cancel)
    worker._query.assert_called_once()


def test_no_early_release_or_wrong_way_chunk():
    obs = Observation(POSE, np.zeros((2048, 3)), False, 0)
    dest = [12, 92, -11, -45, 90, POSE[-1]]
    start, goal = tool(POSE), tool(dest)
    bad = start.copy()
    bad[:3, 3] -= goal[:3, 3] - start[:3, 3]
    for chunk in (
        {"targets": [goal, goal], "grips": [1, 0]},
        {"targets": [bad], "grips": [0]},
    ):
        with pytest.raises(ValueError):
            steer(chunk, obs, dest)
    assert steer({"targets": [goal], "grips": [0]}, obs, dest)[5] == POSE[5]


def test_worker_only_accepts_a_checked_tail_at_rest():
    robot, arm, _bus, timer, route = fixture()
    robot.begin_transfer("a", route)
    robot.cycle(arm, 0.01)
    for _ in range(250):
        timer.now += 0.01
        robot.refresh_scan("a", 0)
        robot.cycle(arm, 0.01)
        if robot.snapshot()["scan_settled"]:
            break
    assert robot.snapshot()["scan_settled"]
    changed = replace(route, goals=route.goals[1:])
    with pytest.raises(ValueError):
        robot.scan.revise(replace(robot.scan_permit, route=changed, index=1))
    good = replace(route, goals=route.goals[:-1])
    robot.refresh_scan("a", 1, continuation=good)
    timer.now += 0.01
    robot.cycle(arm, 0.01)
    assert robot.scan.route is good
    robot.pause()
    with pytest.raises(ValueError):
        robot.refresh_scan("a", 2, continuation=route)


def test_miss_requires_a_second_view_and_only_one_retry():
    s, t = station()
    try:
        raw = t.route.goals[1][1]
        t.route = replace(
            t.route, goals=(("Lift", raw), ("Clear rim", raw), ("Carry", raw))
        )
        t.opening = (*raw[:5], raw[5] + 100)
        t.grip_origin = np.zeros(3)
        miss = Reading("miss", AXIS, Mock())
        assert t.decide(s, "Lift", miss)
        assert t.proposed is None
        t.index = 1
        assert t.decide(s, "Clear rim", miss)
        assert t.tries == 2 and t.grip_origin is None
        assert t.proposed.goals[-1] == ("Set opening", t.opening)
        with pytest.raises(ValueError, match="twice"):
            t.decide(s, "Lift", miss)
        with pytest.raises(ValueError, match="uncertain"):
            t.decide(s, "Carry", miss)
        s.rig.robot.begin_transfer.assert_not_called()
    finally:
        s.close()


def test_cancel_during_inference_discards_result():
    s, t = station()
    try:
        t.job = Mock()
        t.owner = object()
        s.phase = "transfer"
        s.command("transfer_end", owner=t.owner, token=t.ticket)
        assert t.cancel.is_set() and s.transfer is None
        t.job.cancel.assert_called_once()
        s.rig.robot.refresh_scan.assert_not_called()
    finally:
        s.close()
