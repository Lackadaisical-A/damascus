from collections import deque
import time
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from bno085_reader.joystick_calibration import JoystickCalibration
from robot_control.arm import Arm
from robot_control.joints import BODY, JOINTS
from robot_control.wearable import WearableRobot
from wearable_test.io import WearableHub
from damascus import session, voice
from damascus.rig import Rig
from damascus.simulation import observe
from tests.test_session import advance


def test_relax_writes_only_six_zeros_and_checks_readback():
    arm = Arm.__new__(Arm)
    arm.bus = Mock()
    off = dict.fromkeys(JOINTS, 0)
    arm.bus.sync_read.return_value = off
    assert arm.release_for_teaching() == off
    arm.bus.sync_write.assert_called_once_with(
        "Torque_Enable", off, normalize=False, num_retry=0
    )
    arm.bus.sync_read.assert_called_once_with(
        "Torque_Enable", list(JOINTS), normalize=False, num_retry=0
    )
    arm.hold_enabled()
    assert arm.bus.sync_write.call_count == 1
    arm.bus.write.assert_not_called()
    for bad in ({**off, "gripper": 1}, {}):
        arm.bus.sync_read.return_value = bad
        with pytest.raises(ValueError, match="six motors"):
            arm.release_for_teaching()


def test_hand_release_serial_queue_honors_stop_and_does_not_need_imus():
    robot = WearableRobot("fake", JoystickCalibration())
    arm = Mock(spec=Arm)
    arm.bus = Mock()
    arm.bus.sync_read.side_effect = lambda field, names, **kw: dict.fromkeys(
        names, 2048 if field == "Present_Position" else 1
    )
    arm.limits.return_value = (256, 3840)
    arm.release_for_teaching.return_value = dict.fromkeys(JOINTS, 0)
    robot.request("release_for_teaching", "old")
    robot.pause()
    robot.cycle(arm, 0.01)
    arm.release_for_teaching.assert_not_called()
    robot.request("release_for_teaching", "current")
    robot.cycle(arm, 0.01)
    state = robot.snapshot()
    assert state["enable_request"]["ok"]
    assert not state["enabled"] and not state["claw_enabled"]
    assert not any(state["torque"].values())
    arm.release_for_teaching.assert_called_once()
    for fn in (
        arm.latch_and_enable,
        arm.latch_gripper_and_enable,
        arm.move_raw,
        arm.move_gripper,
        arm.hold_enabled,
    ):
        fn.assert_not_called()
    robot.request("release_for_teaching", "cancel")
    arm.validate_motion.side_effect = robot.pause
    robot.cycle(arm, 0.01)
    assert not robot.snapshot()["enable_request"]["ok"]
    arm.release_for_teaching.assert_called_once()


def test_hand_guiding_requires_explicit_release_and_stays_passive(monkeypatch):
    monkeypatch.setattr(voice, "key", lambda: None)
    rig = Mock(
        camera=Mock(),
        ports=["test_arm", "test_paul", "test_imu"],
        model=SimpleNamespace(mounts=None),
        online=True,
        fresh=False,
        reset_detected=True,
    )
    rig.frame = SimpleNamespace(calibrated=True, cloud=observe(0).cloud, stable=True)
    rig.poll.return_value = None
    rig.missing.side_effect = lambda: Rig.missing(rig)
    rig.relaxed.return_value = True
    rig.observe.side_effect = lambda **kw: observe(s.now - start)
    s = session.Session(rig, Mock(ready=True), Mock(enabled=False))
    try:
        s.command("method", target="hand")
        assert s.hand and rig.hand
        s.command("prepare")
        advance(s, 2)
        assert s.phase == "ready"
        for action in ("click", "confirm", "hand_begin"):
            s.command(action)
        s.voice_state = "thinking"
        s.command("hand_begin", supported=True)
        s.voice_state = ""
        s.last_heartbeat = s.now - 2
        s.command("hand_begin", supported=True)
        s.last_heartbeat = s.now
        assert not s.authorized and s.phase == "ready"
        rig.release_for_teaching.assert_not_called()
        owner = object()
        s.command("hand_begin", supported=True, owner=owner)
        rig.release_for_teaching.assert_called_once()
        assert s.phase == "relaxing"
        s.command("hand_grip", owner=owner, target="open")
        rig.hand_input.assert_not_called()
        start = s.now
        for _ in range(6):
            advance(s, 0.1)
        assert s.phase == "teaching" and len(s.samples) >= 4
        for source, target in [(None, "open"), (object(), "close"), (owner, "enable")]:
            s.command("hand_grip", owner=source, target=target)
        rig.hand_input.assert_not_called()
        s.command("hand_grip", owner=owner, target="close")
        rig.hand_input.assert_called_once_with("close")
        rig.align.assert_not_called()
        rig.aligned.assert_not_called()
        s.command("method", target="paul")
        assert s.hand and s.phase == "teaching"
        rig.relaxed.return_value = False
        with pytest.raises(ValueError, match="Motor release"):
            advance(s, 0.2)
        s.command("stop")
        assert s.phase == "stopped" and not s.authorized
        s.command("hand_grip", owner=owner, target="open")
        rig.hand_input.assert_called_once_with("close")
        s.command("method", target="paul")
        assert not rig.hand and not s.hand
        s.command("hand_begin", supported=True)
        rig.release_for_teaching.assert_called_once()
        s.command("prepare")
        advance(s, 2)
        assert s.phase == "preparing" and "wearable" in s.message
    finally:
        s.close()


@pytest.mark.parametrize("hand", [True, False])
def test_hardware_capture_uses_measured_jaws_even_with_stale_grasp_state(hand):
    rig = Rig.__new__(Rig)
    rig.hand, rig.started = hand, True
    rig.robot, rig.camera, rig.model, rig.gestures = Mock(), Mock(), Mock(), Mock()
    rig.hub = WearableHub("test_wroom", "test_s3")  # No serial threads started.
    rig._bounds = (1000, 2000)
    rig.revision, rig.epoch, rig.ticket = 1, None, "hand-release"
    rig.history = deque()
    cloud = observe(0).cloud
    actual = [12, -25, 15, 40, 6]
    for stamp, pct in [(1.0, 20), (1.1, 80)]:
        if hand:
            rig.hub.boards["wroom"].epoch += 1
        rig.robot.snapshot.return_value = dict(
            connected=True,
            seen=time.monotonic(),
            sample_time=stamp,
            message="relaxed",
            positions={"gripper": 1000 + pct * 10},
            matching={
                key: dict(actual_deg=angle, preview_deg=99)
                for key, angle in zip(BODY, actual)
            },
            grasp={"holding": pct == 80},  # Deliberately contradict the measured jaws.
            can_enable=False,
        )
        rig.camera.current.return_value = SimpleNamespace(
            stamp=stamp, cloud=cloud, calibrated=True
        )
        assert rig.poll() is None
        observation = rig.observe()
        assert observation.pose == [*actual, pct]
        assert observation.opened == (pct == 80)
        assert rig.camera.gripper[2] == (pct == 20)
        assert not rig.robot.submit_reference.call_args.args[2]
    assert rig.reset_detected == hand and rig.ticket == "hand-release"
    assert rig.model.invalidate_reference.call_count == int(hand)
    rig.robot.pause.assert_not_called()
    rig.robot.request.assert_not_called()


def test_relaxed_requires_positive_ack_and_all_six_motors_off():
    r = SimpleNamespace(
        ticket="ok",
        state=dict(enabled=False, claw_enabled=False, torque=dict.fromkeys(JOINTS, 0)),
    )
    assert not Rig.relaxed(r)
    r.state["enable_request"] = dict(id="ok", ok=True)
    assert Rig.relaxed(r)
    r.state["torque"]["gripper"] = 1
    with pytest.raises(ValueError):
        Rig.relaxed(r)
    del r.state["torque"]["gripper"]
    with pytest.raises(ValueError):
        Rig.relaxed(r)
