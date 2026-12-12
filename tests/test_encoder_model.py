"""Perception-only encoder conversion and replay of a completed local scan."""

import json
import math
import time
from concurrent.futures import Future
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from damascus import pad_scan, workspace
from damascus.encoder import EncoderModel
from damascus.pad_detector import project
from damascus.policy import BODY, KIN, tool
from damascus.scan_fit import adjust, offset_model, path_check, solve
from damascus.session import Session
from robot_control.pose_scan import POSES
from robot_control.urdf_mapping import TICKS_PER_DEGREE, JointMapping
from tests.test_pad_scan import P, W, fake_bus

MAPPING = JointMapping(KIN.limits, trim_deg={"wrist_roll": 45})
LIMITS = dict(
    zip(BODY, [(500, 2900), (900, 3390), (800, 3100), (600, 3000), (0, 4095)])
)
DIR = dict.fromkeys(BODY, 1)
MODEL = EncoderModel.create(MAPPING, LIMITS, DIR, W, b"arm-a")
OFFSETS = (5, -3, -8, 65)


def synthetic_scan():
    """Simulate quantized legacy feedback and camera observations in a second frame."""
    pairs = []
    calibrated = replace(MODEL, offsets=OFFSETS)
    for _, angles in POSES:
        ticks = MAPPING.raw_targets(dict(zip(BODY, np.deg2rad(angles))), LIMITS, DIR)
        rounded = {name: round(raw) for name, raw in ticks.items()}
        old = MAPPING.urdf_angles(rounded, LIMITS, DIR)
        old = [math.degrees(old[j]) for j in BODY] + [1.0]
        actual = tool(calibrated.pose(old))[:3, 3]
        xyz = adjust(actual, W, [-5, 10, -2])
        pairs.append([old, [*project(P, xyz)[0], *xyz]])
    return {
        "before": {
            k: v
            for k, v in asdict(W).items()
            if k not in ("model_offsets", "encoder_id")
        },
        "projection": P,
        "measurements": pairs,
        "results": {
            "accepted": len(pairs),
            "poses": [{"name": name, "angles": q} for name, q in POSES],
            "checks": [{"reason": "Confirmed", "frames": 3, "hits": 3} for _ in pairs],
        },
    }


def test_encoder_preserves_commands_directions_trim_and_grip():
    angles = dict(zip(BODY, np.deg2rad([-28, 44, -17, 20, 55])))
    for sign in [-1, 1]:
        direction = dict.fromkeys(BODY, sign)
        raw = MAPPING.raw_targets(angles, LIMITS, direction)
        zero = MAPPING.raw_targets(dict.fromkeys(BODY, 0.0), LIMITS, direction)
        encoder = EncoderModel.create(MAPPING, LIMITS, direction, W)
        actual = encoder.pose([*np.rad2deg(list(angles.values())), 34])
        assert actual[:-1] == pytest.approx(
            [sign * (raw[j] - zero[j]) / TICKS_PER_DEGREE for j in BODY]
        )
        assert actual[-2:] == pytest.approx([55, 34])
        assert MAPPING.raw_targets(angles, LIMITS, direction) == raw
        assert MAPPING.urdf_angles(raw, LIMITS, direction) == pytest.approx(angles)


def test_offset_fk_matches_full_urdf_and_rechecks_path():
    obs, _ = pad_scan.read_matches(synthetic_scan(), W, P, MODEL, review=True)
    pred = np.array([tool(a)[:3, 3] for a, _ in obs])
    exact = [tool(np.array(a) + [0, *OFFSETS, 0])[:3, 3] for a, _ in obs]
    np.testing.assert_allclose(offset_model(obs)(pred, OFFSETS), exact, atol=1e-9)
    model = replace(MODEL, offsets=OFFSETS)
    start = POSES[-1][1]
    route, gap = path_check(start, W, P, model, 1)
    assert gap >= 65
    assert (
        route[0]
        == project(P, tool(model.pose(POSES[0][1]))[:3, 3])[0].round(1).tolist()
    )
    with pytest.raises(ValueError):
        path_check(start, W, P, replace(model, offsets=(5, -3, -8, 104)), 1)
    with pytest.raises(ValueError):
        path_check(start, replace(W, height=5), P, model, 1)


def test_recheck_requires_same_camera_arm_and_pose_diversity():
    data = synthetic_scan()
    with pytest.raises(ValueError, match="camera"):
        pad_scan.read_matches(
            data, W, {**P, "eye": [0.12, 0.5, 0.3]}, MODEL, review=True
        )
    with pytest.raises(ValueError, match="rail"):
        pad_scan.read_matches(data, replace(W, travel=10), P, MODEL, review=True)
    fitted = replace(W, encoder_id=MODEL.key, model_offsets=OFFSETS)
    with pytest.raises(ValueError, match="predates"):
        pad_scan.read_matches(
            data, fitted, P, replace(MODEL, offsets=OFFSETS), review=True
        )
    with pytest.raises(ValueError, match="connected arm"):
        wrong = EncoderModel.create(
            MAPPING, {**LIMITS, "elbow_flex": (700, 3195)}, DIR, W
        )
        pad_scan.read_matches(data, W, P, wrong, review=True)
    with pytest.raises(ValueError, match="complete"):
        pad_scan.read_matches(
            {**data, "interruption": "stop"}, W, P, MODEL, review=True
        )
    obs, _ = pad_scan.read_matches(data, W, P, MODEL, review=True)
    with pytest.raises(ValueError):
        solve(obs[:5] + obs[6:], W, P, MODEL)
    with pytest.raises(ValueError, match="below"):
        solve([(a, np.array(p) - [0, 0, 0, 0, 0.05]) for a, p in obs], W, P, MODEL)


def test_fitted_model_guides_the_first_tip_search_without_counting_a_hit(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(pad_scan, "BASE", tmp_path)
    robot, arm, bus, _ = fake_bus(POSES[-1][1])
    model = replace(MODEL, offsets=OFFSETS)
    command = [*POSES[-1][1], 1]
    pose = model.pose(command)
    frame = SimpleNamespace(
        stamp=time.perf_counter(),
        calibrated=True,
        lock_data=(1,),
        rms=2,
        color=SimpleNamespace(shape=(720, 1280, 3)),
        projection=P,
        generation=1,
    )
    rig = SimpleNamespace(
        camera=Mock(fixed=None),
        online=True,
        frame=frame,
        state=robot.snapshot(),
        pose=pose,
        command_pose=command,
        encoder=model,
        robot=robot,
        history=[(frame.stamp, pose, False)] * 6,
    )
    scan = pad_scan.PadScan(
        rig, replace(W, encoder_id=model.key, model_offsets=OFFSETS), "tab"
    )
    pool = Mock()
    scan.sample(SimpleNamespace(rig=rig, pool=pool), frame)
    np.testing.assert_array_equal(pool.submit.call_args.args[-1], np.zeros(3))
    assert scan.offset is None and "guide" not in scan.data
    assert not scan.matches and not scan.data["accepted"] and not bus.writes
    arm.latch_and_enable.assert_not_called()


def test_recheck_converts_height_once_and_cannot_arm(tmp_path, monkeypatch):
    directory = tmp_path / ".runtime"
    directory.mkdir()
    monkeypatch.setattr(pad_scan, "BASE", tmp_path)
    monkeypatch.setattr(workspace, "FILE", directory / "workspace.json")
    report = directory / "pad-scan.local.json"
    data = synthetic_scan()
    # This paper measurement was 3 mm too large. Move only the coordinate origin.
    data["before"]["height"] += 3
    data["projection"] = {**P, "eye": [*P["eye"][:2], P["eye"][2] - 0.003]}
    for a, p in data["measurements"]:
        p[4] -= 0.003
    report.write_text(json.dumps(data))
    original = report.read_bytes()
    W.save()
    pose = MODEL.pose([*POSES[-1][1], 1])
    frame = SimpleNamespace(
        stamp=time.perf_counter(),
        calibrated=True,
        color=SimpleNamespace(shape=(720, 1280, 3)),
        projection=P,
        generation=1,
        lock_data=(1,),
        rms=2,
    )
    rig = SimpleNamespace(
        robot=Mock(),
        camera=Mock(fixed=None),
        online=True,
        frame=frame,
        pose=pose,
        command_pose=[*POSES[-1][1], 1],
        encoder=MODEL,
        stop=Mock(),
        close=Mock(),
        history=[(frame.stamp, pose, False)] * 6,
        state={"enabled": False, "claw_enabled": False},
    )
    s = Session(rig, Mock(), Mock())

    def submit(f, *args):
        result = Future()
        result.set_result(f(*args))
        return result

    monkeypatch.setattr(s.pool, "submit", submit)
    try:
        s.command("scan_refit", owner="one")
        assert s.pad_scan and s.pad_scan.data["state"] == "review", (
            s.notice,
            s.message,
        )
        assert report.read_bytes() == original and s.workspace == W
        assert s.pad_scan.data["report"]["heldMm"] < 5
        assert s.pad_scan.data["report"]["modelOffsets"][-1] == pytest.approx(
            65, abs=10
        )
        s.command("scan_begin", owner="one", clear=True, closeJaws=True)
        assert s.phase == "stopped" and not s.pad_scan.powered
        s.command("scan_apply", owner="another")
        assert s.workspace == W
        frame.stamp = time.perf_counter()
        s.command("scan_apply", owner="one")
        result = workspace.Workspace.load()
        assert (
            result == s.workspace and result.height == W.height and result.model_offsets
        )
        assert not EncoderModel.create(MAPPING, LIMITS, DIR, result, b"arm-b").offsets
        assert (
            EncoderModel.create(MAPPING, LIMITS, DIR, result, b"arm-a").offsets
            == result.model_offsets
        )
        s.command("workspace", **{**asdict(result), "model_offsets": [1, 2, 3, 4]})
        assert s.workspace.model_offsets == result.model_offsets
        rig.robot.begin_scan.assert_not_called()
        rig.robot.request.assert_not_called()
    finally:
        s.close()
