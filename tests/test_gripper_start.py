"""Wearable gripper tests with a simulated serial bus. No hardware access."""

import math

import pytest

from bno085_reader.joystick_calibration import JoystickCalibration
from robot_control.joints import BODY, JOINTS
from robot_control.joystick import JoystickClaw
from tests.test_pad_scan import START, fake_bus

CAL = JoystickCalibration()
BOUNDS = (1704, 3231)
MID = sum(BOUNDS) / 2


def stick(now, y=CAL.center_y):
    return {
        "x": CAL.center_x,
        "y": y,
        "epoch": 1,
        "sequence": 1,
        "seen": now,
        "pressed": False,
    }


def claw_at(position, reverse=False):
    claw = JoystickClaw(calibration=CAL, reverse=reverse, speed=2, max_lead=0.2)
    claw.enable(stick(1), position, BOUNDS, 1)
    return claw


@pytest.mark.parametrize("position", [1704, 1718, 2309, 2468, 3231])
def test_neutral_never_chases_midpoint_on_start_or_resume(position):
    claw = claw_at(position)
    for i in range(150):
        t = 1.1 + i * 0.01
        assert (
            claw.step(
                stick(t, CAL.center_y + 40), position, -32, 0.1, t, aligning=i < 40
            )
            is None
        )
    assert claw.waiting and not claw.needs_center
    assert claw.previous == position
    claw.pause()
    claw.enable(stick(3), position, BOUNDS, 3)
    assert claw.step(stick(3.05), position, -32, 0.05, 3.05) is None


@pytest.mark.parametrize(
    "y, reverse, sign", [(0, False, 1), (4095, False, -1), (0, True, -1)]
)
def test_pickup_requires_recenter_and_fresh_sustained_direction(y, reverse, sign):
    claw = claw_at(2309, reverse)

    def step(t, value, **kwargs):
        return claw.step(stick(t, value), 2309, -32, 0.1, t, **kwargs)

    assert step(1.05, y, aligning=True) is None
    assert step(1.2, y) is None and claw.needs_center
    assert step(1.23, CAL.center_y) is None
    assert step(1.25, y) is None
    assert claw.step(stick(1.25, y), 2309, -32, 0.1, 1.31) is None
    assert step(1.32, CAL.center_y) is None
    assert step(1.36, y) is None
    assert step(1.39, y) is None
    first = step(1.42, y)
    assert 0 < sign * (first - 2309) < 9
    assert not claw.waiting
    for i in range(25):
        target = step(1.43 + 0.01 * i, y)
        assert 0 < sign * (target - 2309) <= 0.035 * (BOUNDS[1] - BOUNDS[0]) + 1e-8
    assert 0 < -sign * (step(1.7, 4095 - y) - 2309) < 9
    for i in range(50):
        target = claw.step(stick(1.8 + i * 0.01), target, 0, 0.01, 1.8 + i * 0.01)
    assert target == MID


def test_partial_close_from_nearly_closed_cannot_open_jaws():
    claw = claw_at(1718)
    for t in [1.01, 1.12]:
        assert claw.step(stick(t, 3000), 1718, 0, 0.01, t) is None
    assert claw.step(stick(1.15, 4095), 1718, 0, 0.01, 1.15) is None
    assert 1704 <= claw.step(stick(1.2, 4095), 1718, 0, 0.01, 1.2) < 1718


@pytest.mark.parametrize("load", [350, -356])
def test_waiting_does_not_mask_a_load_or_stale_joystick(load):
    claw = claw_at(2309)
    with pytest.raises(ValueError, match="startup hold at 40%"):
        claw.step(stick(1.1), 2309, load, 0.01, 1.1)
    with pytest.raises(ValueError, match="stale"):
        claw.step(stick(1.1), 2309, 0, 0.01, 1.6)


@pytest.mark.parametrize("fault", [True, False])
def test_serial_worker_holds_start_until_y_moves_and_checks_load_before_write(fault):
    robot, arm, bus, timer = fake_bus()
    bus.position["gripper"] = 2309
    robot.source_target = lambda packet: dict(
        zip(BODY, map(math.radians, START), strict=True)
    )

    def tick(y=CAL.center_y):
        timer.now += 0.01
        robot.submit(
            {
                "valid": True,
                "epoch": 1,
                "published": timer.now,
                "seen": timer.now,
                "joystick": stick(timer.now, y),
                "reverse": dict.fromkeys(JOINTS, False),
            }
        )
        robot.cycle(arm, 0.01)

    robot.request("enable_arm", "first")
    tick()
    assert robot.enabled and robot.aligning
    arm.latch_gripper_and_enable.assert_called_once_with(2309)
    for _ in range(8):
        tick()
    arm.move_gripper.assert_not_called()
    if fault:
        writes = len(bus.writes)
        bus.load["gripper"] = -356
        tick()
        assert not robot.enabled and not robot.claw.enabled
        assert "356 >= 350" in robot.snapshot()["message"]
        assert "during alignment" in robot.snapshot()["message"]
        assert len(bus.writes) == writes
        arm.hold_enabled.assert_called_once()
        arm.move_gripper.assert_not_called()
        arm.release_for_teaching.assert_not_called()
        return
    for _ in range(90):
        tick()
    assert robot.snapshot()["claw_input"] == "waiting"
    arm.move_gripper.assert_not_called()
    for _ in range(8):
        tick(0)
    assert robot.snapshot()["claw_input"] == "active"
    assert 2309 < bus.position["gripper"] < 2363
    robot.pause()
    tick()
    assert robot.snapshot()["claw_input"] == "off"
