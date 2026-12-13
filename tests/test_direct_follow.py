"""Drive the PAUL serial worker against synthetic IMU and encoder data."""

import math

import pytest

from robot_control.joints import BODY, JOINTS
from robot_control.tuning import apply_values
from robot_control.urdf_mapping import TICKS_PER_DEGREE
from tests.test_gripper_start import stick
from tests.test_pad_scan import START, fake_bus

ROLL = "wrist_roll"


def controller(**settings):
    robot, arm, bus, timer = fake_bus(**settings)
    source = dict(zip(BODY, map(math.radians, START), strict=True))
    robot.source_target = lambda packet: source.copy()

    def tick(load=0, dt=0.01, fresh=True):
        timer.now += dt
        bus.load[ROLL] = load
        if fresh:
            robot.submit(
                {
                    "valid": True,
                    "epoch": 1,
                    "published": timer.now,
                    "seen": timer.now,
                    "joystick": stick(timer.now),
                    "reverse": dict.fromkeys(JOINTS, False),
                }
            )
        robot.cycle(arm, dt)

    robot.request("enable_arm", "first")
    return robot, arm, bus, source, tick


def following(**settings):
    robot, arm, bus, source, tick = controller(**settings)
    for _ in range(60):
        tick()
    assert robot.enabled and not robot.aligning
    source[ROLL] += math.radians(20)
    tick()
    return robot, arm, bus, tick


@pytest.mark.parametrize("joint", BODY)
@pytest.mark.parametrize("sign", [-1, 1])
def test_direct_servo_limit_is_inclusive_for_every_arm_joint(joint, sign):
    robot, arm, bus, tick = following()
    for effort in (650, 652, 664, 820, 999, 1000):
        bus.load[joint] = sign * effort
        writes = len(bus.writes)
        tick(bus.load.get(ROLL, 0))
        if effort < 1000:
            assert robot.enabled and len(bus.writes) == writes + 1
            arm.hold_enabled.assert_not_called()
    assert not robot.enabled and not robot.claw.enabled
    assert robot.wrist_check is None
    assert f"{joint} 1000 >= 1000" in robot.snapshot()["message"]
    arm.hold_enabled.assert_called_once()
    tick()
    assert len(bus.writes) == writes


def test_direct_alignment_then_first_tick_small_target_and_reversal():
    robot, _, bus, source, tick = controller()
    start = bus.position[ROLL]
    source[ROLL] += math.radians(18)
    tick()
    tick()
    assert abs(bus.writes[-1][ROLL] - start) / TICKS_PER_DEGREE == pytest.approx(0.9)
    for _ in range(80):
        tick()
    assert not robot.aligning
    previous = bus.writes[-1][ROLL]
    for delta in [1, -1, 20, -20]:
        source[ROLL] += math.radians(delta)
        tick()
        current = bus.writes[-1][ROLL]
        assert abs(current - previous) / TICKS_PER_DEGREE == pytest.approx(
            min(2.4, abs(delta))
        )
        previous = current


@pytest.mark.parametrize("value", [-1, math.nan, math.inf, False])
def test_only_valid_filter_settings(value):
    robot, *_ = controller()
    with pytest.raises(ValueError, match="response_ms"):
        apply_values(robot.config, {"response_ms": value})


@pytest.mark.parametrize("load", [664, -664, 650])
def test_moving_roll_holds_until_fresh_low_reading_and_fresh_input(load):
    robot, arm, bus, tick = following(max_load=650)
    before = len(bus.writes)
    measured = bus.position.copy()
    tick(load)
    assert robot.enabled and robot.snapshot()["flags"][ROLL] == "LOAD HOLD"
    assert robot.previous == {n: measured[n] for n in BODY}
    tick(32, fresh=False)
    arm.hold_enabled.assert_called_once()
    assert len(bus.writes) == before
    tick(32)
    assert robot.enabled and len(bus.writes) == before + 1
    assert robot.snapshot()["wrist_event"] == {
        "state": "cleared",
        "peak": abs(load),
        "next": 32,
    }
    assert abs(bus.writes[-1][ROLL] - measured[ROLL]) <= 2.4 * TICKS_PER_DEGREE + 1e-8
    tick(load)  # a repeat within half a second must latch a pause
    assert not robot.enabled and not robot.claw.enabled
    assert "high arm load" in robot.snapshot()["message"]
    arm.latch_and_enable.assert_called_once()
    arm.release_for_teaching.assert_not_called()


@pytest.mark.parametrize("fault", ["repeat", "near", "late", "pause", "stop", "stale"])
def test_wrist_check_never_reenables_after_interruption(fault):
    robot, arm, bus, tick = following(max_load=650)
    before = len(bus.writes)
    tick(664)
    if fault == "pause":
        robot.pause()
    if fault == "stop":
        arm.release_for_teaching.return_value = dict.fromkeys(JOINTS, 0)
        robot.pause("Stop", release=True)
    if fault == "stale":
        for _ in range(6):
            tick(32, fresh=False)
    else:
        tick(
            {"repeat": 664, "near": 620}.get(fault, 32),
            dt=0.06 if fault == "late" else 0.01,
        )
    tick()
    assert robot.wrist_check is None
    assert not robot.enabled and not robot.claw.enabled
    assert len(bus.writes) == before
    assert arm.release_for_teaching.call_count == int(fault == "stop")
    arm.latch_and_enable.assert_called_once()


@pytest.mark.parametrize(
    "fault", ["startup", "alignment", "no progress", "large", "other", "end"]
)
def test_wrist_exceptions_pause_immediately(fault):
    if fault in ("startup", "alignment"):
        robot, arm, bus, source, tick = controller(max_load=650)
        if fault == "alignment":
            source[ROLL] += math.radians(20)
            tick()
            tick()
    else:
        robot, arm, bus, tick = following(max_load=650)
        if fault == "no progress":
            bus.position[ROLL] = robot.snapshot()["positions"][ROLL]
        if fault == "other":
            bus.load["elbow_flex"] = -650
        if fault == "end":
            _, high = robot.limits[ROLL]
            robot.status["positions"][ROLL] = high - 30
            robot.previous[ROLL] = bus.position[ROLL] = high - 10
    before = len(bus.writes)
    tick(820 if fault == "large" else 664)
    assert "high arm load" in robot.snapshot()["message"]
    assert not robot.enabled and not robot.claw.enabled and robot.wrist_check is None
    assert len(bus.writes) == before
    arm.release_for_teaching.assert_not_called()
