"""Run PAUL's actual IMU retargeter and serial control loop on a fake bus."""

from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from robot_control.arm import Arm, BODY
from robot_control.wearable import WearableRobot
from bno085_reader.joystick_calibration import JoystickCalibration
from wearable_test.model import ArmModel
from wearable_test.io import DemoHub


def test_passive_observation_at_unpowered_endpoint_keeps_motion_checks_strict():
    arm = Arm.__new__(Arm)
    arm.bus = Mock()
    arm.calibration = {
        n: SimpleNamespace(range_min=881, range_max=3376, homing_offset=0)
        for n in (*BODY, "gripper")
    }
    positions = dict.fromkeys(arm.calibration, 2048)
    registers = {"Homing_Offset": 0, "Operating_Mode": 0, "Torque_Enable": 0}
    arm.bus.sync_read.side_effect = lambda field, names, **kwargs: {
        n: positions[n] for n in names
    }
    arm.bus.read.side_effect = lambda field, name, **kwargs: registers[field]
    assert not arm.validate_observation()
    for endpoint in (880, 3377):
        positions["shoulder_lift"] = endpoint
        assert arm.validate_observation() == ["shoulder_lift"]
        with pytest.raises(ValueError, match="motion refused"):
            arm.validate_motion()
        for field in registers:
            registers[field] = 1
            with pytest.raises(ValueError, match="motion refused"):
                arm.validate_observation()
            registers[field] = 0
    positions["shoulder_lift"] = 879
    with pytest.raises(ValueError, match="motion refused"):
        arm.validate_observation()
    positions["shoulder_lift"], positions["gripper"] = 2048, 880
    with pytest.raises(ValueError, match="motion refused"):
        arm.validate_observation()
    arm.bus.write.assert_not_called()
    arm.bus.sync_write.assert_not_called()


class Centered(DemoHub):
    def snapshot(self):
        snapshot = super().snapshot()
        snapshot["wroom"]["joystick"].update(x=1360, y=1810, pressed=False)
        return snapshot


def test_read_only_alignment_and_faults():
    robot = WearableRobot("fake", JoystickCalibration())
    hub = Centered()
    robot.bind_hub(hub)
    hub.pose = "A"
    model = ArmModel()
    model.calibrate(hub.frame("A"), hub.frame("B"))
    robot.submit_reference(model, hub.snapshot(), True, "", 1, {}, robot.clock())
    arm = Mock(spec=Arm)
    arm.bus = Mock()
    loads = {}

    def read(field, joints, **kwargs):
        return {
            n: 2048
            if field == "Present_Position"
            else 1
            if field == "Torque_Enable"
            else loads.get(n, 0)
            for n in joints
        }

    arm.bus.sync_read.side_effect = read
    arm.limits.return_value = (256, 3840)
    arm.positions.return_value = dict.fromkeys(BODY, 2048)
    arm.validate_gripper.return_value = 2048
    robot.cycle(arm, 0.01)
    assert robot.snapshot()["can_enable"]
    arm.move_raw.assert_not_called()
    arm.latch_and_enable.assert_not_called()
    robot.request("enable_arm", "cancelled")
    robot.pause()
    robot.cycle(arm, 0.01)
    assert not robot.snapshot()["enable_request"]["ok"]
    arm.latch_and_enable.assert_not_called()
    robot.request("enable_arm", "approved")
    robot.cycle(arm, 0.01)
    status = robot.snapshot()
    assert status["enable_request"]["ok"], status["message"]
    assert status["enabled"] and status["claw_enabled"] and status["aligning"]
    arm.latch_and_enable.assert_called_once_with(arm.positions.return_value)
    robot.cycle(arm, 0.01)
    arm.move_raw.assert_called_once()
    loads[BODY[0]] = 1000
    robot.cycle(arm, 0.01)
    assert not robot.snapshot()["enabled"]
    arm.hold_enabled.assert_called_once()
    arm.move_raw.assert_called_once()
    robot.reference_state["ui_seen"] -= 2
    robot.refresh_input()
    with pytest.raises(ValueError, match="unresponsive"):
        robot.checked_packet()
