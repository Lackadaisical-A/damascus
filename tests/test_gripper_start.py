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
def test_first_tick_and_reversals_use_full_speed_after_recentering(y, reverse, sign):
    claw = claw_at(2309, reverse)

    def step(t, value, **kwargs):
        return claw.step(stick(t, value), 2309, -32, 0.01, t, **kwargs)

    assert step(1.05, y, aligning=True) is None
    assert step(1.2, y) is None and claw.needs_center
    assert step(1.23, CAL.center_y) is None
    travel = BOUNDS[1] - BOUNDS[0]
    first = step(1.24, y)
    assert sign * (first - 2309) == pytest.approx(0.02 * travel)
    assert not claw.waiting
    for i in range(25):
        target = step(1.25 + 0.01 * i, y)
        assert 0 < sign * (target - 2309) <= 0.2 * travel + 1e-8
    assert sign * (target - 2309) == pytest.approx(0.2 * travel)
    assert -sign * (step(1.50, 4095 - y) - 2309) == pytest.approx(0.02 * travel)
    for i in range(50):
        target = claw.step(stick(1.8 + i * 0.01), target, 0, 0.01, 1.8 + i * 0.01)
    assert target == MID


def test_partial_close_from_nearly_closed_cannot_open_jaws():
    claw = claw_at(1718)
    for t in [1.01, 1.12]:
        assert claw.step(stick(t, 3000), 1718, 0, 0.01, t) is None
    assert claw.step(stick(1.15, 4095), 1718, 0, 0.01, 1.15) == 1704


@pytest.mark.parametrize("load", [350, -356])
def test_waiting_does_not_mask_a_load_or_stale_joystick(load):
    claw = claw_at(2309)
    with pytest.raises(ValueError, match="startup hold at 40%"):
        claw.step(stick(1.1), 2309, load, 0.01, 1.1)
    with pytest.raises(ValueError, match="stale"):
        claw.step(stick(1.1), 2309, 0, 0.01, 1.6)


@pytest.mark.parametrize("peak", [388, -388])
def test_bottle_contact_cancels_lead_then_regulates_grip(peak):
    position = round(BOUNDS[0] + 0.38 * (BOUNDS[1] - BOUNDS[0]))
    claw = claw_at(position)

    def step(i, load, y=4095):
        now = 1 + i * 0.01
        return claw.step(stick(now, y), position, load, 0.01, now)

    assert step(1, 32) < position - 20
    assert step(2, peak) == position
    assert not claw.grasp.holding and claw.last_contact == {"load": 388, "opening": 38}
    for i in range(3, 18):
        assert position - 12 <= step(i, 210) <= position + 4
    assert claw.grasp.holding and claw.enabled
    assert step(18, 120, y=0) > position
    assert not claw.grasp.holding and claw.relief is None


def test_contact_spike_does_not_report_a_pickup_or_stop_further_closing():
    claw = claw_at(2309)
    for i, load in enumerate([20, 388, *([32] * 16)]):
        now = 1 + i * 0.01
        target = claw.step(stick(now, 4095), 2309, load, 0.01, now)
        assert not claw.grasp.holding
    assert claw.enabled and claw.relief is None and target < 2309 - 12


@pytest.mark.parametrize("mode", ["large", "opening", "sustained", "uncommanded"])
def test_grip_relief_is_only_for_brief_commanded_closure(mode):
    claw = claw_at(2309)
    y = 0 if mode == "opening" else 4095
    if mode != "uncommanded":
        claw.step(stick(1.01, y), 2309, 0, 0.01, 1.01)
    if mode == "sustained":
        for i in range(12):
            t = 1.02 + 0.01 * i
            assert claw.step(stick(t, y), 2309, 388, 0.01, t) == 2309
    with pytest.raises(ValueError, match="high gripper load"):
        claw.step(stick(1.15, y), 2309, 800 if mode == "large" else 388, 0.01, 1.15)


def test_serial_worker_relieves_388_at_38_percent_without_interrupting_following():
    robot, arm, bus, timer = fake_bus()
    robot.source_target = lambda packet: dict(
        zip(BODY, map(math.radians, START), strict=True)
    )
    # An object stops further jaw travel while the wearer holds the stick closed.
    arm.move_gripper.side_effect = None
    position = bus.position["gripper"] = round(
        BOUNDS[0] + 0.38 * (BOUNDS[1] - BOUNDS[0])
    )

    def tick(y, load):
        timer.now += 0.01
        bus.load["gripper"] = load
        robot.submit(
            {
                "epoch": 1,
                "published": timer.now,
                "seen": timer.now,
                "valid": True,
                "joystick": stick(timer.now, y),
                "reverse": dict.fromkeys(JOINTS, False),
            }
        )
        robot.cycle(arm, 0.01)

    robot.request("enable_arm", "grip")
    for _ in range(60):
        tick(CAL.center_y, 24)
    tick(4095, 24)
    tick(4095, -388)
    arm.move_gripper.assert_called_with(position)
    assert robot.snapshot()["grip_relief"]
    for _ in range(15):
        tick(4095, -200)
    state = robot.snapshot()
    assert state["enabled"] and state["claw_enabled"] and state["grasp"]["holding"]
    assert state["grip_contact"] == {"load": 388, "opening": 38}
    assert state["controls"]["gripper_contact_load"] == 180
    assert state["controls"]["gripper_hold_load"] == 120
    assert state["controls"]["gripper_max_load"] == 350
    arm.hold_enabled.assert_not_called()
    arm.release_for_teaching.assert_not_called()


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
    assert bus.position["gripper"] == pytest.approx(2309 + 0.16 * 1527, abs=1)
    robot.pause()
    tick()
    assert robot.snapshot()["claw_input"] == "off"
