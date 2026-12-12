import time
from unittest.mock import Mock

import numpy as np
import pytest

from damascus.camera import Camera, Frame
from damascus.fixed_camera import FixedCamera
from damascus.session import Session


def reference():
    rng = np.random.default_rng(33)
    bgr = rng.integers(0, 255, size=(240, 480, 3), dtype=np.uint8)
    d = np.full((240, 480), 0.85, dtype=np.float32)
    k = np.array([[470, 0, 240], [0, 470, 120], [0, 0, 1.0]])
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 0.9
    return pose, 2.0, bgr, d, k, -0.18


def test_stationary_rig_keeps_pose_when_marker_is_removed_or_moves():
    args = reference()
    ref = FixedCamera(*args)
    assert ref.check(*args[2:4])
    assert "removed" in ref.status(args[0])
    assert "out of view" in ref.status(None)
    shifted = args[0].copy()
    shifted[0, 3] += 0.1
    assert "shift ignored" in ref.status(shifted)
    np.testing.assert_array_equal(ref.pose, args[0])
    assert ref.check(*args[2:4])


def test_motion_behind_bench_and_isolated_depth_noise_do_not_break_lock():
    pose, rms, bgr, depth, k, floor = reference()
    ref = FixedCamera(pose, rms, bgr, depth, k, floor)
    # The left of this synthetic image is more than 15 cm behind the base.
    bgr[:, :150] = 0
    depth[:, :150] += 0.3
    u, v = np.rint(ref.corners[:, 0]).astype(int).T
    assert u.min() > 150
    depth[v, u] += 0.1
    assert ref.check(bgr, depth)
    assert not ref.failed


def test_large_camera_shift_or_coverage_invalidates_reference_until_unlock():
    args = reference()
    for moved in [np.roll(args[2], 11, axis=1), np.zeros_like(args[2])]:
        ref = FixedCamera(*args)
        assert not ref.check(moved, args[3])
        assert not ref.check(*args[2:4])
        assert "recalibrate" in ref.status(None)
    ref = FixedCamera(*args)
    assert not ref.check(args[2], args[3] + 0.08)
    with pytest.raises(ValueError):
        FixedCamera(args[0], args[1], np.zeros_like(args[2]), *args[3:])


def test_lock_requires_a_fresh_frame_and_is_cleared_by_reconfiguration():
    camera = Camera()
    with pytest.raises(ValueError):
        camera.lock_reference("lock")
    pose, rms, bgr, d, k, floor = reference()
    camera.frame = Frame(
        time.perf_counter(),
        None,
        [],
        {},
        bgr,
        True,
        rms=rms,
        lock_data=(pose, d, k, floor),
    )
    camera.lock_reference("lock")
    assert camera.fixed is not None and camera.current() is None
    camera.lock_reference("unlock")
    assert camera.fixed is None and camera.current() is None


def test_lock_commands_exclude_teaching_and_prediction_and_protect_calibration():
    camera = Camera()
    rig = Mock(camera=camera)
    s = Session(rig, Mock(), Mock(enabled=False))
    try:
        pose, rms, bgr, depth, k, floor = reference()
        camera.frame = Frame(
            time.perf_counter(),
            None,
            [],
            {},
            bgr,
            True,
            rms=rms,
            generation=camera.request[0],
            lock_data=(pose, depth, k, floor),
        )
        s.phase = "teaching"
        s.command("reference", target="lock")
        assert camera.fixed is None
        s.phase = "stopped"
        s.command("reference", target="lock")
        ref = camera.fixed
        assert ref is not None and rig.frame is None
        s.command("workspace", forward=0)
        assert "unlock" in s.notice and camera.fixed is ref
        s.phase = "processing"
        s.command("reference", target="unlock")
        assert camera.fixed is ref
        s.phase = "stopped"
        s.command("reference", target="unlock")
        assert camera.fixed is None
        rig.stop.assert_not_called()
        rig.connect.assert_not_called()
    finally:
        s.close()
