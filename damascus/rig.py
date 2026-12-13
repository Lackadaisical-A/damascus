"""Adapter for PAUL. One serial owner, independent of voice, camera and inference."""

import os
import time
import uuid
from collections import deque
from copy import deepcopy
from pathlib import Path

from bno085_reader.joystick_calibration import load_calibration
from robot_control.gestures import ClickGestures
from robot_control.haptics import HapticFeedback
from robot_control.wearable import BODY, Arm, WearableRobot
from wearable_test.configuration import load_model, save_model
from wearable_test.io import WearableHub, fresh_frame
from wearable_test.model import ROLES, quaternion_angle, stable_average

from .camera import Camera
from .encoder import EncoderModel
from .policy import BASE, HOME, Observation, tool

CACHE = BASE / ".runtime"
MOUNTS = CACHE / "wearable.local.json"
RANGES = {
    "c": "elbow_max_deg",
    "d": "shoulder_max_deg",
    "e": "pan_left_deg",
    "f": "pan_right_deg",
}


class Rig:
    def __init__(self):
        self.ports = [
            os.getenv(k, p)
            for k, p in zip(
                ("ROBOT_PORT", "WROOM_PORT", "S3_PORT"), ("COM6", "COM7", "COM8")
            )
        ]
        if len(set(x.upper() for x in self.ports)) != 3:
            raise ValueError("Robot, WROOM and S3 need separate serial ports")
        self.camera = Camera()
        self.hub = WearableHub(*self.ports[1:])
        self.gestures = ClickGestures()
        self.epoch = None
        self.revision = 0
        self.calibration = Path(
            os.getenv(
                "ARM_CALIBRATION",
                Path.home()
                / ".cache/huggingface/lerobot/calibration/robots/so_follower/my_so101_follower.json",
            )
        )
        self.model, _ = load_model(CACHE / "settings.local.json", MOUNTS)
        self.range_draft = None
        self.joy = load_calibration()
        self.robot = WearableRobot(
            self.ports[0],
            self.joy,
            arm_factory=lambda port: Arm(port, self.calibration),
        )
        self.robot.bind_hub(self.hub)
        self.robot.haptics = HapticFeedback(self.hub, self.robot)
        self.history = deque(maxlen=60)
        self.started = False
        self.online = self.fresh = self.centered = False
        self.pose = HOME
        self.encoder = None
        self.encoder_source = None
        self.command_pose = None
        self.preview = None
        self.state = {}
        self.reason = "Waiting for hardware"
        self.frame = None
        self.capture = None
        self.ticket = None
        self.reset_detected = False
        self.hand = False

    def start(self):
        self.camera.thread.start()
        self.hub.start()
        self.robot.haptics.start()

    def connect(self):
        if not self.calibration.exists():
            raise ValueError(
                "Missing LeRobot SO-101 calibration. Set ARM_CALIBRATION in .env."
            )
        if not self.started:
            self.robot.start()
            self.started = True
        elif self.robot.snapshot()["can_reconnect"]:
            self.robot.reconnect()

    def poll(self):
        self.frame = self.camera.current()
        self.robot.haptics.heartbeat()
        snap = self.hub.snapshot()
        now = time.monotonic()
        epoch = tuple(b["epoch"] for b in snap.values())
        self.reset_detected = self.epoch is not None and epoch != self.epoch
        if self.reset_detected:
            self.model.invalidate_reference()
            self.range_draft = None
            if not self.hand:
                self.stop()
        self.epoch = epoch
        joy = snap["wroom"]["joystick"]
        click = None
        if joy and 0 <= now - joy["seen"] < 0.25:
            # This input remains available before the robot is connected or calibrated.
            click = self.gestures.update(joy["pressed"], epoch, now)
            self.centered = not joy["pressed"] and not any(
                self.joy.normalized(joy["x"], joy["y"]).values()
            )
        else:
            self.centered = False
            self.gestures.reset()
            joy = None
        self.fresh = False
        try:
            frame, seq = fresh_frame(snap, now)
            self.imu_frame = frame
            self.fresh = bool(joy and all(b["connected"] for b in snap.values()))
            if self.fresh and self.capture is not None:
                for key, q in frame.items():
                    if self.last_seq.get(key) != seq[key]:
                        self.capture[key].append(q)
                        self.last_seq[key] = seq[key]
        except ValueError:
            pass
        self.robot.submit_reference(
            self.model,
            snap,
            not self.hand
            and self.fresh
            and self.model.calibrated
            and self.capture is None,
            "Wearable not ready",
            self.revision,
            {},
            now,
        )
        s = self.state = self.robot.snapshot()
        self.online = s["connected"] and 0 <= time.monotonic() - s["seen"] < 0.25
        self.reason = (
            s["message"] if self.started else "Arm connection starts during setup"
        )
        self.preview = None
        if self.online:
            lo, hi = self.grip_bounds
            pct = 100 * (s["positions"]["gripper"] - lo) / (hi - lo)
            self.command_pose = [s["matching"][key]["actual_deg"] for key in BODY] + [
                max(0, min(pct, 100))
            ]
            if "raw_limits" in s:
                workspace = self.camera.request[1]
                source = (s["raw_limits"], workspace)
                if self.encoder_source != source:
                    self.encoder = EncoderModel.create(
                        self.robot.joint_mapping,
                        s["raw_limits"],
                        self.robot.config["raw_direction"],
                        workspace,
                        self.calibration.read_bytes(),
                    )
                    self.encoder_source = source
                    self.history.clear()
            encoder = getattr(self, "encoder", None)
            self.pose = (
                encoder.pose(self.command_pose) if encoder else self.command_pose
            )
            if s["can_enable"] and all(
                s["matching"][key]["preview_deg"] is not None for key in BODY
            ):
                self.preview = [s["matching"][key]["preview_deg"] for key in BODY] + [
                    50
                ]
                if encoder:
                    self.preview = encoder.pose(self.preview)
            if not self.history or self.history[-1][0] != s["sample_time"]:
                # Both teaching methods use encoder travel for the binary
                # policy state. Servo effort does not identify a pickup.
                opened = pct >= 36
                self.camera.gripper = (s["sample_time"], tool(self.pose), not opened, pct)
                self.history.append((s["sample_time"], self.pose, opened))
        else:
            self.camera.gripper = None
        return click

    @property
    def grip_bounds(self):
        if not hasattr(self, "_bounds"):
            import json

            c = json.loads(self.calibration.read_text())["gripper"]
            self._bounds = (c["range_min"], c["range_max"])
        return self._bounds

    def missing(self):
        gaps = []
        if not self.online:
            gaps.append(f"SO-101 on {self.ports[0]}")
        if not self.hand and not self.fresh:
            gaps.append(f"wearable on {self.ports[1]} and {self.ports[2]}")
        if self.frame is None:
            gaps.append("Gemini 2 camera")
        elif not self.frame.calibrated:
            gaps.append("table marker and valid desk depth")
        elif getattr(self.frame, "stack", None) is not None:
            view = self.frame.stack
            if not view.get("teachingReady", self.frame.stable) or not all(
                key in view for key in ("ring", "peg")
            ):
                gaps.append("a steady view of the ring and peg")
        elif self.frame.cloud is None:
            if "Block" not in self.frame.labels:
                if getattr(self.frame, "can", None):
                    gaps.append("upright can wall")
                elif getattr(self.frame, "bottle", None):
                    gaps.append(
                        "open rim and white bottle body"
                        if "rimVisible" in self.frame.bottle
                        else "bottle cap and wall"
                    )
                else:
                    gaps.append("block selection")
            if "Tray" not in self.frame.labels:
                gaps.append("tray selection")
            if len(self.frame.labels) == 2:
                gaps.append("valid object depth")
        elif not self.frame.stable:
            gaps.append("a steady view of both objects")
        return gaps

    def begin_capture(self):
        self.capture = {n: [] for n in ("wroom", "s3_imu1", "s3_imu2")}
        self.last_seq = {}

    def at_reference(self):
        return (
            self.fresh
            and self.centered
            and self.model.calibrated
            and all(
                quaternion_angle(self.imu_frame[k], q) < 15
                for k, q in self.model.reference.items()
            )
        )

    @property
    def ranges_saved(self):
        return bool(self.model.mounts) and all(
            key in self.model.motion_ranges for key in RANGES.values()
        )

    @property
    def range_angles(self):
        ranges = (self.range_draft or self.model).motion_ranges
        return [round(ranges[k]) if k in ranges else None for k in RANGES.values()]

    def learn_range(self, stage, frame):
        # Keep a working copy until all four poses validate. A canceled redo
        # must leave both the live mapping and its saved profile intact.
        if stage == "c":
            self.range_draft = deepcopy(self.model)
            for key in RANGES.values():
                self.range_draft.motion_ranges.pop(key, None)
        draft = self.range_draft
        if (
            draft is None
            or not self.model.calibrated
            or stage
            != next(
                (k for k, name in RANGES.items() if name not in draft.motion_ranges),
                None,
            )
        ):
            raise RuntimeError("Recenter the wearable before learning ranges.")
        draft.capture_motion_range(stage.upper(), frame)
        if stage != "f":
            return False
        save_model(draft, MOUNTS)
        self.model, self.range_draft = draft, None
        self.revision += 1
        return True

    def complete(self, stage):
        capture, self.capture = self.capture, None
        sensors = (ROLES["upper"],) if stage == "d" else capture
        avg = {k: stable_average(capture[k]) for k in sensors}
        if stage in RANGES:
            return self.learn_range(stage, avg)
        if stage == "b":
            self.model.calibrate(self.a, avg)
        elif stage == "recenter":
            self.model.recenter(avg)
        elif all(a != "Auto" for a in self.model.settings["axes"].values()):
            self.model.calibrate(avg)
        else:
            self.a = avg
            return False
        self.revision += 1
        if stage != "recenter":
            save_model(self.model, MOUNTS)
        return True

    def align(self):
        if (
            self.hand
            or self.missing()
            or not self.centered
            or not self.preview
            or not self.model.calibrated
        ):
            raise ValueError(
                "Recheck setup, release the button and center the joystick."
            )
        self.ticket = uuid.uuid4().hex
        self.robot.request("enable_arm", self.ticket)

    def release_for_teaching(self):
        if (
            not self.hand
            or self.missing()
            or self.state["enabled"]
            or self.state["claw_enabled"]
        ):
            raise ValueError("Stop following and check setup before hand teaching.")
        self.ticket = uuid.uuid4().hex
        self.robot.request("release_for_teaching", self.ticket)

    def relaxed(self):
        reply = self.state.get("enable_request")
        if not self.ticket or not reply or reply["id"] != self.ticket:
            return False
        if not reply["ok"]:
            raise ValueError(reply["detail"])
        # The only allowed exception is gripper-only torque confirmed by
        # this release's serial worker after a keyboard command.
        grip = self.state.get("hand_grip")
        jaw_powered = bool(
            grip
            and grip.get("powered") is True
            and self.state.get("hand_grip_ticket") == self.ticket
        )
        if (
            self.state["enabled"]
            or self.state["claw_enabled"]
            or any(self.state["torque"].get(joint) != 0 for joint in BODY)
            or self.state["torque"].get("gripper") != int(jaw_powered)
        ):
            raise ValueError("Motor release is unverified. Support the arm and stop.")
        return True

    def hand_input(self, action):
        if self.hand and self.online and self.relaxed():
            self.robot.hand_input(self.ticket, action)

    def aligned(self):
        answer = self.state["enable_request"]
        if not answer or answer["id"] != self.ticket:
            return False
        if not answer["ok"]:
            raise ValueError(answer["detail"])
        if not self.state["enabled"] or not self.state["claw_enabled"]:
            raise ValueError(self.reason)
        return not self.state["aligning"]

    def observe(self, allow_covered=False):
        if not self.history or self.frame is None or not self.frame.calibrated:
            return None
        f = self.frame
        cloud = f.cloud
        if cloud is None and allow_covered and f.tracking == "covered":
            cloud = f.estimate
        if cloud is None and allow_covered and getattr(self, "hand", False):
            cloud = getattr(f, "provisional", None)
        if cloud is None:
            return None
        stamp, pose, opened = min(self.history, key=lambda x: abs(x[0] - f.stamp))
        if abs(stamp - f.stamp) > 0.075:
            return None
        return Observation(pose, cloud, opened, f.stamp, estimated=f.cloud is None)

    def stop(self, *, release=False):
        self.capture = None
        self.range_draft = None
        self.ticket = None
        self.robot.pause(
            "Operator stop" if release else "Operator hold", release=release
        )
        self.history.clear()
        self.camera.gripper = None

    def close(self):
        self.stop()
        self.robot.close()
        self.hub.close()
        self.camera.close()
