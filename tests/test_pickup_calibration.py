"""Pickup alignment regressions. The only serial device here is a fake bus."""

import json
import time
from concurrent.futures import Future
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from damascus import camera, pad_scan
from damascus.encoder import EncoderModel, reach_pose, swept_poses
from damascus.feedback import Reading, pickup_error
from damascus.open_jaws import JawReading
from damascus.pad_detector import project
from damascus.plane import wide_table
from damascus.policy import tool
from damascus.scan_fit import PRIOR_PICKUP, adjust, path_check, solve_pickup
from damascus.transfer_plan import decode
from robot_control.pose_scan import HOLDOUT, PICKUP_POSES, POSES
from tests.test_encoder_model import DIR, LIMITS, MAPPING, MODEL, OFFSETS
from tests.test_pad_scan import P, W, fake_bus
from tests.test_transfer import station

ENC = replace(MODEL, offsets=OFFSETS)
DESK = replace(W, encoder_id=ENC.key, model_offsets=OFFSETS)


def tilted_desk(workspace=DESK):
    # A camera looking straight down through a biased marker frame. The
    # true desk falls about 20 mm between the marker and the pickup region.
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = [0.31, 0, workspace.z + 0.75]
    k = np.array([[710.0, 0, 640], [0, 710.0, 360], [0, 0, 1.0]])
    y, x = np.indices((720, 1280))
    x = (x - 640) / 710
    y = (360 - y) / 710
    normal = np.array([0.034, -0.049, 1.0])
    normal /= np.linalg.norm(normal)
    origin = np.array(workspace.origin)
    floor = origin - normal * workspace.screen_mm / 1000
    depth = ((pose[:3, 3] - floor) @ normal) / (
        normal[2] - normal[0] * x - normal[1] * y
    )
    depth += np.random.default_rng(1).normal(0, 0.001, depth.shape)
    u, v = 0.31 + x * depth, y * depth
    # Tray, elevated arm support and a missing patch in the middle.
    depth[(u > 0.34) & (v > 0.10) & (v < 0.24)] -= 0.026
    depth[u < 0.14] -= 0.128
    distance = np.hypot(u - 0.307, v + 0.066)
    depth[distance < 0.022] = 0
    return pose, depth, k, normal, distance


@pytest.mark.parametrize("rise", [0, 7.4])
def test_wide_plane_uses_exposed_desk_and_keeps_marker_ray(rise):
    w = replace(DESK, screen_mm=rise, source="phone" if rise else "paper")
    pose, depth, k, normal, _ = tilted_desk(w)
    refined, stats = wide_table(pose, depth, k, w)
    assert stats["pickupDeltaMm"] == pytest.approx(-21, abs=2)
    assert stats["pickupRmsMm"] < 1.5 and stats["pickupTiles"] >= 8
    assert refined[2, :3] == pytest.approx(normal @ pose[:3, :3], abs=0.002)
    for transform in (pose, refined):
        ray = (w.origin - transform[:3, 3]) @ transform[:3, :3]
        if transform is pose:
            prior = ray / ray[2]
        else:
            assert ray / ray[2] == pytest.approx(prior)
    second, _ = wide_table(refined, depth, k, w)
    np.testing.assert_allclose(second, refined, atol=0.002)


@pytest.mark.parametrize("step", [False, True])
def test_wide_plane_requires_same_surface_at_pickup(step):
    pose, depth, k, _, distance = tilted_desk()
    if step:
        depth[distance < 0.14] -= 0.025
    else:
        depth[distance < 0.14] = 0
    with pytest.raises(ValueError, match="pickup|plane"):
        wide_table(pose, depth, k, DESK)


def observations():
    pairs = []
    for _, q in PICKUP_POSES:
        pose = ENC.pose([*q, 1.0])
        actual = tool(np.add(pose, [0, 1, -1, 1, 3, 0]))[:3, 3]
        xyz = adjust(actual, DESK, [-3, 6, -1])
        pairs.append((pose, [*project(P, xyz)[0], *xyz]))
    return pairs


def sweep_observations(route, trim=(2.7, 3.0)):
    pairs = []
    for i, (_, degrees) in enumerate(route):
        q = ENC.pose([*degrees, 1.0])
        corrected = reach_pose(q, trim)
        xyz = adjust(tool(corrected)[:3, 3], DESK, [4.0, -7.0, -2.6])
        if route[i][0] == "Right edge":
            xyz[2] += 0.037
        pairs.append((q, [*project(P, xyz)[0], *xyz]))
    return pairs


@pytest.mark.parametrize("route", [PRIOR_PICKUP, PICKUP_POSES])
def test_limit_rejects_fixed_fit_and_checks_sweep_independently(route):
    pairs = sweep_observations(route)
    args = DESK, P, ENC, range(18), route is PRIOR_PICKUP
    proposal, report = solve_pickup(pairs, *args)
    assert "Elbow" in report["fixedLimit"]
    assert report["excluded"] == ["Right edge"]
    assert proposal.reach_trim == pytest.approx((2.7, 3.0), abs=0.05)
    assert (
        proposal.model_offsets == DESK.model_offsets and proposal.height == DESK.height
    )
    assert report["pickupBeforeMm"] > 15 and report["pickupMm"] < 0.5
    # Corrupting the reserved stop must not select another fit.
    held = pairs[HOLDOUT][1]
    held[4] += 0.009
    held[:2] = project(P, held[2:])[0]
    with pytest.raises(ValueError, match="Independent Pickup low"):
        solve_pickup(pairs, *args)
    with pytest.raises(ValueError, match="Lift correction"):
        solve_pickup(sweep_observations(route, (3, 6)), *args)


@pytest.mark.parametrize("trim", [(3.0, 2.9), (-2.5, -3.0)])
def test_corrected_pose_and_servo_targets_are_exact_inverses(trim):
    workspace = replace(DESK, pickup_fit=True, reach_trim=list(trim))
    model = EncoderModel.create(MAPPING, LIMITS, DIR, workspace, b"arm-a")
    assert model.reach_trim == trim
    other = EncoderModel.create(MAPPING, LIMITS, DIR, workspace, b"arm-b")
    assert not other.reach_trim and not other.offsets
    gripper = (1704, 3231)
    for bearing in (-60, -40, -32, 0, 14, 15, 36):
        q = [bearing, 41, 16, -14, 84, 55]
        measured = reach_pose(q, trim)
        assert reach_pose(measured, trim, inverse=True) == pytest.approx(q)
        raw = model.raw_pose(measured, gripper)
        assert raw == ENC.raw_pose(q, gripper)
        assert decode(raw, model, gripper) == pytest.approx(measured, abs=0.06)
    a = [-52, 25, 0, 0, 85]
    b = [23, 45, 0, 0, 85]
    path = swept_poses(reach_pose(a, trim), reach_pose(b, trim), 50, model)
    assert np.max(abs(np.diff(path, axis=0))) <= 1.5 + 1e-9
    original = np.array([reach_pose(q, trim, inverse=True) for q in path])
    for bearing in (-40, 15):
        assert np.isclose(original[:, 0], bearing).any()
    assert original[:, 1] == pytest.approx(25 + (original[:, 0] + 52) * 20 / 75)
    assert path_check(POSES[-1][1], workspace, P, model, 1, pickup=True)[1] >= 65


@pytest.mark.parametrize("trim", [(4, 0), (0, float("nan")), (0,), ("1", 2)])
def test_invalid_reach_trim_is_never_loaded(trim):
    with pytest.raises(ValueError):
        replace(DESK, pickup_fit=True, reach_trim=trim)


def test_fit_refines_existing_offsets_and_excludes_low_pose():
    pairs = observations()
    proposal, report = solve_pickup(pairs, DESK, P, ENC, range(18))
    assert report["used"] == 17 and report["pickupCount"] == 4
    assert report["pickupBeforeMm"] > 10 and report["pickupMm"] < 1
    assert proposal.model_offsets == pytest.approx(
        np.add(OFFSETS, [1, -1, 1, 3]), abs=0.5
    )
    assert proposal.pickup_fit and proposal.height == DESK.height
    assert not DESK.pickup_fit and DESK.model_offsets == OFFSETS
    held = pairs[HOLDOUT][1]
    held[2] += 0.002
    held[:2] = project(P, held[2:])[0]
    updated, checked = solve_pickup(pairs, DESK, P, ENC, range(18))
    assert updated == proposal and checked["pickupMm"] > report["pickupMm"]
    held[2] += 0.008
    held[:2] = project(P, held[2:])[0]
    with pytest.raises(ValueError, match="Independent Pickup low"):
        solve_pickup(pairs, DESK, P, ENC, range(18))


@pytest.mark.parametrize(
    "skip, message",
    [
        ([HOLDOUT], "independent"),
        ([1, 2], "pickup-area"),
        ([11], "rolls"),
    ],
)
def test_incomplete_scan_cannot_change_saved_calibration(skip, message):
    pairs = observations()
    indices = [i for i in range(18) if i not in skip]
    with pytest.raises(ValueError, match=message):
        solve_pickup([pairs[i] for i in indices], DESK, P, ENC, indices)


def test_same_extended_route_reaches_serial_worker_and_checks_joint_limits():
    start = POSES[-1][1]
    route, clearance = path_check(start, DESK, P, ENC, 1, pickup=True)
    assert len(route) == 18 and clearance >= 65
    robot, arm, _, _ = fake_bus(start)
    robot.begin_scan("t", start, pickup=True, close_jaws=True)
    robot.cycle(arm, 0.01)
    assert robot.scan.labels == [name for name, _ in PICKUP_POSES]
    assert len(robot.scan.goals) == len(route)
    assert robot.scan.speed == 12
    arm.move_raw.assert_not_called()
    with pytest.raises(ValueError, match="raised"):
        path_check([15, 99, -8, -53, 90], DESK, P, ENC, 52, pickup=True)


def test_camera_only_changes_registration_after_apply(monkeypatch):
    pose, depth, k, normal, _ = tilted_desk()
    monkeypatch.setattr(camera, "locate_marker", lambda *a: pose)
    monkeypatch.setattr(camera, "refine_plane", lambda *a: (pose, 1.0))
    assert camera.check_table(None, k, depth, DESK)[0] is pose
    active = replace(DESK, pickup_fit=True)
    new, _ = camera.check_table(None, k, depth, active)
    assert new[2, :3] == pytest.approx(normal @ pose[:3, :3], abs=0.002)
    frame = SimpleNamespace(
        projection=camera.base_projection(new, k, 1280, 720),
        lock_data=(new, depth, k, DESK.z),
        stamp=time.perf_counter(),
    )
    assert pad_scan.pickup_projection(frame, active)[0] is frame.projection


def test_both_model_and_local_floor_must_agree_at_pickup():
    assert pickup_error(np.array([0.002, 0.0, -0.003]), 0.001) < 0.005
    assert pickup_error(np.array([0.0, 0.0, -0.004]), -0.002) >= 0.005
    assert pickup_error(np.array([0.0, 0.0, -0.006]), 0.005) >= 0.005


@pytest.mark.parametrize("gap,blocked", [(0.003, False), (0.005, True), (0.009, True)])
def test_live_align_requires_fresh_pickup_check(monkeypatch, gap, blocked):
    s, transfer = station()
    try:
        transfer.workspace = replace(s.workspace, pickup_fit=True)
        transfer.bottle = object()
        rig = s.rig
        obs = rig.observe()
        transfer.since = s.now
        transfer.optical_stamp = obs.stamp
        monkeypatch.setattr("damascus.transfer.stationary", lambda _: True)

        def inspect(*_):
            return Reading("table", np.array([0.31, -0.06]), obs)

        monkeypatch.setattr("damascus.transfer.inspect", inspect)
        for _ in range(3):
            job = Future()
            job.set_result(JawReading(np.array([gap, 0, 0]), "matched"))
            transfer.optics.append(job)
        transfer.readings = [inspect(), inspect()]
        if blocked:
            with pytest.raises(ValueError, match="Pickup-height error"):
                transfer.observe(s, "Align", rig.frame)
        else:
            checked = transfer.observe(s, "Align", rig.frame)
            assert checked.pad_delta[0] == gap
        assert transfer.diagnostic["pickupErrorMm"] == pytest.approx(gap * 1000)
        assert not transfer.proposed
        rig.robot.refresh_scan.assert_not_called()
    finally:
        s.close()


def test_pickup_history_is_selected_by_view_only(tmp_path, monkeypatch):
    monkeypatch.setattr(pad_scan, "BASE", tmp_path)
    latest = tmp_path / ".runtime" / "pad-scan.local.json"
    previous = latest.with_name(pad_scan.PREVIOUS_REPORT)
    session = SimpleNamespace(notice="")
    scan = SimpleNamespace(
        pickup=True,
        workspace=DESK,
        encoder=ENC,
        projection=P,
        matches=observations(),
        data={
            "accepted": 18,
            "poses": [{"name": label, "angles": q} for label, q in PICKUP_POSES],
            "checks": [{"reason": "Confirmed", "hits": 3, "frames": 3}] * 18,
        },
    )
    pad_scan.PadScan.save_report(scan, session)
    original = latest.read_bytes()
    scan.projection = {**P, "eye": [0.271, *P["eye"][1:]]}
    pad_scan.PadScan.save_report(scan, session)
    current = latest.read_bytes()
    pad_scan.PadScan.save_report(scan, session, "interrupted")
    assert previous.read_bytes() == original and latest.read_bytes() == current
    assert not session.notice
    args = latest, DESK, P, ENC, True
    record, pairs, _, used_previous = pad_scan.review_measurements(*args)
    assert used_previous and len(pairs) == 18 and record == json.loads(original)
    for invalid in (
        {"encoderId": "x" * 64},
        {"before": asdict(replace(DESK, travel=5))},
        {"projection": scan.projection},
        {"interruption": "halted"},
        {"pickup": False},
    ):
        previous.write_text(json.dumps({**record, **invalid}))
        with pytest.raises(pad_scan.ViewMismatch):
            pad_scan.review_measurements(*args)
    previous.write_bytes(original)
    # A poor measurement from a compatible view must fail on its own merits.
    measurement = record["measurements"][HOLDOUT][1]
    measurement[4] += 0.014
    measurement[:2] = project(P, measurement[2:])[0]
    latest.write_text(json.dumps(record))
    _, pairs, prior, used_previous = pad_scan.review_measurements(*args)
    assert not used_previous
    with pytest.raises(ValueError, match="Independent Pickup low"):
        solve_pickup(pairs, DESK, prior, ENC, range(18))


@pytest.mark.parametrize("previous", [False, True])
def test_pickup_report_requires_fresh_review_and_explicit_apply(
    tmp_path, monkeypatch, previous
):
    s, _ = station()
    try:
        s.transfer = None
        s.workspace = DESK
        s.rig.encoder = ENC
        s.rig.command_pose = POSES[-1][1]
        s.rig.state.update(enabled=False, claw_enabled=False, scan_index=None)
        pose, depth, k, _, _ = tilted_desk()
        now = time.perf_counter()
        s.rig.frame = camera.Frame(
            now,
            None,
            [],
            {},
            s.rig.frame.color,
            True,
            rms=1,
            projection=P,
            lock_data=(pose, depth, k, DESK.z),
        )
        clock = SimpleNamespace(monotonic=time.monotonic, perf_counter=lambda: now)
        monkeypatch.setattr(pad_scan, "time", clock)
        monkeypatch.setattr(pad_scan, "BASE", tmp_path)
        monkeypatch.setattr(pad_scan, "base_projection", lambda *_: P)
        monkeypatch.setattr("damascus.workspace.FILE", tmp_path / "workspace.json")
        path = tmp_path / ".runtime" / "pad-scan.local.json"
        path.parent.mkdir()
        report = {
            "pickup": False,
            "before": asdict(DESK),
            "encoderId": ENC.key,
            "projection": P,
            "measurements": observations(),
            "results": {
                "accepted": 18,
                "poses": [{"name": name, "angles": q} for name, q in PICKUP_POSES],
                "checks": [{"reason": "Confirmed", "hits": 3, "frames": 3}] * 18,
            },
        }
        path.write_text(json.dumps(report))
        s.command("scan_table", owner="tab")
        assert "Table checked" in s.notice
        s.command("scan_refit", owner="tab")
        assert s.pad_scan is None and "different route" in s.notice
        report["pickup"] = True
        path.write_text(json.dumps(report))
        if previous:
            path.with_name(pad_scan.PREVIOUS_REPORT).write_bytes(path.read_bytes())
            report["projection"] = {**P, "eye": [0.271, *P["eye"][1:]]}
            path.write_text(json.dumps(report))
        s.command("scan_refit", owner="tab")
        assert s.pad_scan, s.notice
        scan = s.pad_scan
        scan.job.result(timeout=5)
        if scan.data["state"] == "fitting":
            scan.finish_fit(s)
        assert scan.data["state"] == "review", s.message
        assert scan.data["previousReport"] is previous
        assert s.workspace == DESK
        s.command("scan_apply", owner="wrong")
        assert s.workspace == DESK
        s.command("scan_apply", owner="tab")
        assert s.workspace.pickup_fit, s.notice
        assert s.workspace == DESK.load()
        s.rig.robot.begin_scan.assert_not_called()
        s.rig.robot.begin_transfer.assert_not_called()
    finally:
        s.close()
