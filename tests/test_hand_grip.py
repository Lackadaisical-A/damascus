"""Exercise the actual physical control cycle using a fake serial bus."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from damascus.rig import Rig
from robot_control.arm import Arm
from robot_control.joints import BODY, JOINTS
from tests.test_pad_scan import fake_bus


def hand_station():
    robot, arm, bus, timer = fake_bus()
    bus.torque.update(dict.fromkeys(JOINTS, 0))
    arm.release_for_teaching.side_effect = lambda: (
        bus.torque.update(dict.fromkeys(JOINTS, 0)) or bus.torque.copy()
    )
    arm.release_hand_gripper.side_effect = lambda: bus.torque.update(gripper=0)
    robot.request("release_for_teaching", "take")

    def tick(action="watch", load=0, dt=0.01):
        timer.now += dt
        bus.load["gripper"] = load
        if action:
            robot.hand_input("take", action)
        robot.cycle(arm, dt)
        state = robot.snapshot()
        assert not state["enabled"] and not state["claw_enabled"]
        arm.move_raw.assert_not_called()
        arm.latch_and_enable.assert_not_called()
        return state

    assert tick(None)["hand_grip"]["state"] == "free"
    return robot, arm, bus, tick


def test_taps_are_binary_and_the_five_arm_joints_stay_relaxed():
    robot, arm, bus, tick = hand_station()
    robot.hand_input("old", "close")
    for _ in range(5):
        tick()
    arm.latch_gripper_and_enable.assert_not_called()
    start = bus.position["gripper"]
    state = tick("open")
    assert state["hand_grip"]["powered"]
    assert "Gripper powered" in state["message"]
    arm.latch_gripper_and_enable.assert_called_once_with(start)
    arm.move_gripper.assert_not_called()
    assert state["torque"] == {**dict.fromkeys(BODY, 0), "gripper": 1}
    rig = SimpleNamespace(ticket="take", state=state)
    assert Rig.relaxed(rig)
    rig.state["hand_grip_ticket"] = "different"
    with pytest.raises(ValueError, match="unverified"):
        Rig.relaxed(rig)
    for expected, end in [("open", 3231), ("closed", 1704)]:
        if expected == "closed":
            tick("close")
        for _ in range(150):
            state = tick()
            assert all(state["torque"][n] == 0 for n in BODY)
        assert state["hand_grip"]["state"] == expected
        assert abs(bus.position["gripper"] - end) <= 7
    arm.latch_gripper_and_enable.assert_called_once()
    assert all(1704 <= c.args[0] <= 3231 for c in arm.move_gripper.call_args_list)


def test_manual_capture_stays_passive_at_the_edge_of_travel():
    _, arm, bus, tick = hand_station()
    bus.position["gripper"] = 1703
    assert tick()["hand_grip"]["state"] == "free"
    assert not tick("open")["enable_request"]["ok"]
    arm.latch_gripper_and_enable.assert_not_called()
    arm.move_gripper.assert_not_called()


def test_delayed_load_at_full_open_still_allows_closing():
    _, _, bus, tick = hand_station()
    assert tick("open")["hand_grip"]["powered"]
    bus.position["gripper"] = 3231
    assert tick()["hand_grip"]["state"] == "open"
    assert tick(load=510)["hand_grip"]["state"] == "limited"
    assert tick("close")["hand_grip"]["state"] == "closing"


def test_already_open_has_no_reason_to_apply_torque():
    _, arm, bus, tick = hand_station()
    bus.position["gripper"] = 3231
    assert not tick("open")["hand_grip"]["powered"]
    arm.latch_gripper_and_enable.assert_not_called()


@pytest.mark.parametrize("sign", [-1, 1])
def test_load_limit_cancels_squeezing_without_ending_the_take(sign):
    robot, arm, bus, tick = hand_station()
    tick("close")
    tick(load=sign * 499)
    pos = bus.position["gripper"]
    assert pos < 2430
    state = tick(load=sign * 500)
    assert state["hand_grip"]["state"] == "limited"
    arm.move_gripper.assert_called_with(pos)
    count = arm.move_gripper.call_count
    for _ in range(10):
        state = tick("close", 60)
    assert state["hand_grip"]["peak"] == 500
    assert arm.move_gripper.call_count == count
    assert tick("open")["hand_grip"]["state"] == "opening"
    assert bus.position["gripper"] > pos
    assert robot.snapshot()["enable_request"]["ok"]


def test_persistent_high_load_releases_only_the_gripper_and_needs_a_new_key():
    _, arm, bus, tick = hand_station()
    tick("close")
    for _ in range(20):
        state = tick(load=525)
    assert state["hand_grip"]["state"] == "released"
    assert "Gripper released" in state["message"]
    assert not any(state["torque"].values())
    arm.release_hand_gripper.assert_called_once()
    arm.release_for_teaching.assert_called_once()
    for _ in range(5):
        tick()
    arm.latch_gripper_and_enable.assert_called_once()
    tick("open")
    assert arm.latch_gripper_and_enable.call_count == 2
    assert bus.torque["gripper"] == 1


@pytest.mark.parametrize(
    "interruption", ["pause", "stop", "stale", "cancel", "during_read", "high_load"]
)
def test_pending_tap_cannot_survive_an_interruption(interruption):
    robot, arm, bus, tick = hand_station()
    robot.hand_input("take", "close")
    if interruption in ("pause", "stop"):
        robot.pause(release=interruption == "stop")
    if interruption == "cancel":
        robot.hand_input("take", "cancel")
    if interruption == "during_read":

        def interrupt():
            robot.pause()
            return bus.position["gripper"]

        arm.validate_gripper.side_effect = interrupt
    tick(
        None,
        500 if interruption == "high_load" else 0,
        0.4 if interruption == "stale" else 0.01,
    )
    for _ in range(3):
        tick()
    arm.latch_gripper_and_enable.assert_not_called()
    arm.move_gripper.assert_not_called()


@pytest.mark.parametrize(
    "interruption", ["blur", "timeout", "stall", "arm", "lost", "stop"]
)
def test_active_stroke_never_resumes_by_itself(interruption):
    robot, arm, bus, tick = hand_station()
    tick("close")
    tick()
    if interruption == "blur":
        robot.hand_input("take", "cancel")
    if interruption == "arm":
        bus.torque["shoulder_pan"] = 1
    if interruption == "lost":
        bus.torque["gripper"] = 0
    if interruption == "stop":
        robot.pause(release=True)
    if interruption == "stall":
        arm.move_gripper.side_effect = None
    for _ in range(40):
        state = tick(None if interruption == "timeout" else "watch")
    if interruption in ("lost", "arm", "stop"):
        assert state["hand_grip"] is None and not state["enable_request"]["ok"]
        if interruption == "stop":
            assert not any(state["torque"].values())
    else:
        assert state["hand_grip"]["state"] == (
            "stalled" if interruption == "stall" else "paused"
        )
        arm.move_gripper.assert_called_with(bus.position["gripper"])
    count = arm.move_gripper.call_count
    for _ in range(3):
        tick()
    assert arm.move_gripper.call_count == count
    arm.latch_gripper_and_enable.assert_called_once()


def test_gripper_release_targets_only_its_own_torque_bit():
    arm = Arm.__new__(Arm)
    arm.bus = Mock()
    arm.bus.read.return_value = 0
    arm.release_hand_gripper()
    arm.bus.write.assert_called_once_with(
        "Torque_Enable", "gripper", 0, normalize=False, num_retry=0
    )
    arm.bus.sync_write.assert_not_called()
    arm.bus.read.return_value = 1
    with pytest.raises(ValueError, match="torque off"):
        arm.release_hand_gripper()
