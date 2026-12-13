"""Physical SO-101 follower for the calibrated Wearable Lab geometry.

Only the worker thread owns COM6. UI updates replace a single latest input;
there is no motion queue. Connecting is read-only; motion needs manual enable.
"""

import json
import logging
import math
import queue
import threading
import time
from collections import deque
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from robot_control.alignment import Alignment
from robot_control.arm import BODY, JOINTS, Arm
from robot_control.gestures import ClickGestures
from robot_control.hand_grip import HandGrip
from robot_control.joystick import JoystickClaw
from robot_control.pose_scan import (
    SCAN_GRIP_CONTACT,
    ScanDrive,
    ScanPermit,
    check_load,
    require_permit,
)
from robot_control.tuning import (
    LEAD_RANGE,
    RANGES,
    apply_values,
    control_values,
    lead_degrees,
    tuning_values,
)
from robot_control.urdf_mapping import JointMapping
from robot_control.transfer import Route, TransferDrive
from wearable_test.io import fresh_frame
from wearable_test.retarget import Retargeter

HERE = Path(__file__).resolve().parent
URDF = HERE.parent / "so101_sim/model/so101_new_calib.urdf"
TICKS_PER_RADIAN = 4095 / (
    2 * math.pi
)  # Matches the vendored LeRobot degree convention.
# Only a moving wrist just above the load limit gets a measured hold and
# recheck. All other overloads latch a pause on the first sample.
ROLL_CHECK_TIMEOUT = 0.050
ROLL_CHECK_COOLDOWN = 0.5


def input_packet(geometry, snapshot, valid, reason, revision, reverse, now):
    joystick = snapshot["wroom"]["joystick"]
    joystick = {
        **(joystick or {}),
        "sequence": int(joystick is not None),
        "epoch": snapshot["wroom"]["epoch"],
    }
    reverse = {name: bool(reverse.get(name, False)) for name in JOINTS}
    samples = [
        sample for board in snapshot.values() for sample in board["samples"].values()
    ]
    return dict(
        geometry=geometry,
        joystick=joystick,
        reverse=reverse,
        epoch=(
            snapshot["wroom"]["epoch"],
            snapshot["s3"]["epoch"],
            revision,
            *reverse.values(),
        ),
        seen=min(sample["seen"] for sample in samples),
        published=now,
        valid=bool(valid and all(board["connected"] for board in snapshot.values())),
        reason=reason,
    )


def load_config(path=HERE / "wearable_config.json"):
    config = json.loads(Path(path).read_text())
    for name, upper in (
        ("speed_deg_s", RANGES["speed_deg_s"][1]),
        ("alignment_deg_s", 120),
        ("control_hz", 100),
        ("max_lead_deg", LEAD_RANGE[1]),
        ("max_load", 1023),
        ("alignment_tolerance_deg", 5),
        ("alignment_settle_s", 2),
        ("alignment_stall_s", 10),
        ("alignment_timeout_s", 45),
    ):
        if (
            isinstance(config[name], bool)
            or not isinstance(config[name], (int, float))
            or not math.isfinite(config[name])
            or not 0 < config[name] <= upper
        ):
            raise ValueError(f"Invalid physical robot setting: {name}")
    if config["control_hz"] < 20:
        raise ValueError("control_hz must be 20..100")
    if config["mapping_mode"] not in ("absolute", "relative"):
        raise ValueError("Invalid mapping_mode")
    if (
        not config["alignment_settle_s"]
        < config["alignment_stall_s"]
        < config["alignment_timeout_s"]
    ):
        raise ValueError("Alignment times must satisfy settle < stall < timeout")
    for name, lead in config["joint_lead_deg"].items():
        if (
            name not in BODY
            or isinstance(lead, bool)
            or not isinstance(lead, (int, float))
            or not math.isfinite(lead)
            or not 0 < lead <= LEAD_RANGE[1]
        ):
            raise ValueError(f"Invalid joint lead bound: {name}")
    if set(config["raw_direction"]) != set(BODY) or any(
        v not in (-1, 1) for v in config["raw_direction"].values()
    ):
        raise ValueError("raw_direction must contain +1 or -1 for each arm joint")
    apply_values(config, tuning_values(config))  # Startup and live bounds agree.
    apply_values(config, control_values(config))
    JoystickClaw(
        speed=config["claw_speed_per_s"],
        max_lead=config["claw_lead_fraction"],
        auto_hold=config.get("gripper_auto_hold", False),
    )
    return config


def bounded_follow(
    anchor, source_anchor, source, previous, measured, limits, dt, config, limited=None
):
    """Anchor at enable, then follow URDF-angle differences without a position jump."""
    desired = {
        n: anchor[n]
        + config["raw_direction"][n] * (source[n] - source_anchor[n]) * TICKS_PER_RADIAN
        for n in BODY
    }
    return bounded_targets(desired, previous, measured, limits, dt, config, limited)


def bounded_targets(
    desired,
    previous,
    measured,
    limits,
    dt,
    config,
    limited=None,
    flags=None,
    previous_config=None,
):
    """Apply optional smoothing, then enforce speed, lead and saved joint limits."""
    if not math.isfinite(dt) or dt < 0:
        raise ValueError("invalid control timing")
    step = math.radians(config["speed_deg_s"]) * TICKS_PER_RADIAN * min(0.1, dt)
    response = config["response_ms"]
    alpha = -math.expm1(-min(0.1, dt) / (response / 1000)) if response else None
    result = {}
    for name in BODY:
        lead = (
            math.radians(config["joint_lead_deg"].get(name, config["max_lead_deg"]))
            * TICKS_PER_RADIAN
        )
        values = (desired[name], previous[name], measured[name], *limits[name])
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"invalid {name} telemetry")
        low, high = limits[name]
        if not low <= measured[name] <= high:
            raise ValueError(f"{name} outside calibrated range")
        tracking_lead = (
            math.radians(lead_degrees(previous_config, name)) * TICKS_PER_RADIAN
            if previous_config
            else lead
        )
        if abs(previous[name] - measured[name]) > max(tracking_lead * 2, 1):
            raise ValueError(
                f"{name} tracking error; arm did not follow its previous target"
            )
        target = desired[name]
        reasons = []
        if not low <= target <= high:
            reasons.append("RANGE")
        if limited is not None and not low <= target <= high:
            limited.append(name)
        target = max(low, min(high, target))
        if alpha is not None:
            target = previous[name] + alpha * (target - previous[name])
        if abs(target - previous[name]) > step:
            reasons.append("RATE")
        target = max(previous[name] - step, min(previous[name] + step, target))
        if abs(target - measured[name]) > lead:
            reasons.append("LEAD")
        target = max(measured[name] - lead, min(measured[name] + lead, target))
        result[name] = max(low, min(high, target))
        if flags is not None:
            flags[name] = " + ".join(reasons)
    return result


class WearableRobot:
    def __init__(
        self,
        port,
        joystick_calibration,
        arm_factory=Arm,
        clock=time.monotonic,
        config=None,
        timer=time.perf_counter,
    ):
        self.haptics = None
        self.auto_enable_claw = (
            True  # Arm enable also starts claw control and haptic feedback.
        )
        self.port, self.arm_factory, self.clock = port, arm_factory, clock
        # Packet age shares the sensors' monotonic clock. Durations and servo
        # slew use perf_counter: Windows Python 3.12 monotonic ticks at 15.625 ms.
        self.timer = timer
        self.config = deepcopy(config) if config is not None else load_config()
        self.startup_tuning = tuning_values(self.config)
        self.pending_config = None
        self.tuning_requested = self.tuning_applied = 0
        self.claw = JoystickClaw(
            calibration=joystick_calibration,
            speed=self.config["claw_speed_per_s"],
            max_lead=self.config["claw_lead_fraction"],
            auto_hold=self.config.get("gripper_auto_hold", False),
        )
        self.configure_claw()
        self.clicks = ClickGestures()
        self.retarget = Retargeter(URDF)
        self.joint_mapping = JointMapping(
            self.retarget.limits, trim_deg=self.config["servo_trim_deg"]
        )
        self.aligning = False
        self.alignment = None
        self.mapping_epoch = None
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.commands = queue.Queue()
        self.packet = None
        self.source_hub = None
        self.reference_state = None
        self.generation = 0
        self.hand_grip = self.hand_command = None
        self.hand_watch = -math.inf
        self.scan = self.scan_permit = None
        self.scan_failure = None
        self.pause_pending = None
        self.pending_reply = None
        self.enabled = False
        self.active_epoch = None
        self.wrist_check = None
        self.last_wrist_check = -math.inf
        self.wrist_event = None
        self.intervals = deque(maxlen=50)
        self.next_timing_log = 0.0
        self.status = dict(
            connected=False,
            enabled=False,
            claw_enabled=False,
            claw_input="off",
            can_enable=False,
            message=f"Connecting to {port} (read only)",
            seen=None,
            positions={},
            loads={},
            torque={},
            targets={},
            loop_hz=0.0,
            read_ms=0.0,
            limited=[],
            input_status="Waiting for wearable readings",
            desired={},
            flags={},
            aligning=False,
            alignment_progress="",
            matching={},
        )
        self.status.update(
            tuning=tuning_values(self.config),
            controls=self.active_controls(),
            tuning_applied=0,
            tuning_requested=0,
            grasp=self.claw.grip_status(),
            enable_request=None,
        )
        self.thread = threading.Thread(
            target=self.run, daemon=True, name="Physical SO101 wearable controller"
        )

    def start(self):
        self.thread.start()

    def reconnect(self):
        """Restart only a stopped serial worker; never replay motion commands."""
        with self.lock:
            if self.closed.is_set():
                raise ValueError("Controller is closed")
            if self.status["connected"] or self.thread.is_alive():
                raise ValueError(
                    "Robot worker is still connected or finishing shutdown"
                )
            self.generation += 1
            self.commands = queue.Queue()
            self.pause_pending = None
            self.scan = self.scan_permit = None
            self.hand_grip = self.hand_command = None
            self.enabled = self.aligning = False
            self.wrist_check = None
            self.alignment = None
            self.claw.pause("Reconnect requires manual enable")
            self.clicks.reset()
            self.status.update(
                connected=False,
                enabled=False,
                claw_enabled=False,
                claw_input="off",
                can_enable=False,
                seen=None,
                loads={},
                positions={},
                targets={},
                aligning=False,
                alignment_progress="",
                grasp=self.claw.grip_status(),
                message=f"Reconnecting {self.port} (read only)...",
            )
            self.thread = threading.Thread(
                target=self.run, daemon=True, name="Physical SO101 wearable controller"
            )
            self.thread.start()

    def connect_arm(self, arm):
        """Bounded read-only retries for power-up/USB timing, with no firmware bypass."""
        for attempt in range(3):
            if self.closed.is_set():
                return False
            try:
                arm.connect()
                return True
            except (ConnectionError, OSError, RuntimeError) as error:
                arm.close()  # Also releases a port opened before a failed handshake.
                message = str(error)
                retryable = isinstance(error, (ConnectionError, OSError)) or (
                    "Missing motor IDs:" in message
                    and "Motors with incorrect model numbers:" not in message
                )
                if not retryable or attempt == 2:
                    raise
                with self.lock:
                    self.generation += 1
                    self.commands = queue.Queue()
                self.note(
                    f"{self.port}: motors not responding. Check motor power and bus cable. Retrying connection ({attempt + 2}/3)..."
                )
                if self.closed.wait(0.5):
                    return False
        return False

    def submit(self, packet):
        with self.lock:
            self.packet = deepcopy(packet)

    def bind_hub(self, hub):
        """Use the existing serial owners; never open ESP32 ports a second time."""
        self.source_hub = hub
        hub.button_stops_feedback = (
            False  # Short clicks belong to Damascus; hold/Stop still stops haptics.
        )

    def submit_reference(self, model, snapshot, valid, reason, revision, reverse, now):
        # The session only publishes immutable calibration/control state. Geometry and
        # fresh sensor reads are computed by the physical worker at its rate.
        state = dict(
            model=deepcopy(model),
            epochs=tuple(snapshot[n]["epoch"] for n in ("wroom", "s3")),
            valid=valid,
            reason=reason,
            revision=revision,
            reverse=dict(reverse),
            ui_seen=now,
        )
        with self.lock:
            self.reference_state = state

    def refresh_input(self):
        if self.source_hub is None:
            return
        with self.lock:
            state = self.reference_state
        if state is None:
            return
        snapshot = self.source_hub.snapshot()
        now = self.clock()
        valid, reason, geometry = False, state["reason"], None
        try:
            if not state["valid"]:
                raise ValueError(reason or "calibrate/recenter the arm")
            if tuple(snapshot[n]["epoch"] for n in ("wroom", "s3")) != state["epochs"]:
                raise ValueError("board/IMU restarted; recenter before re-enabling")
            frame, _ = fresh_frame(snapshot, now)
            geometry = state["model"].geometry(frame)
            valid = True
        except ValueError as error:
            reason = str(error)
        packet = input_packet(
            geometry, snapshot, valid, reason, state["revision"], state["reverse"], now
        )
        packet["ui_seen"] = state["ui_seen"]
        self.submit(packet)

    def request(self, command, request_id=None):
        """Queue for the worker. An enable's outcome is reported in status['enable_request']."""
        if command not in ("enable_arm", "enable_claw", "release_for_teaching"):
            raise ValueError("Unknown robot command")
        with self.lock:
            generation = self.generation
        self.commands.put((command, generation, self.clock(), request_id))

    def begin_scan(self, ticket, start, *, close_jaws=False, pickup=False):
        self._permit_motion(
            ticket, tuple(start), close_jaws is True, None, pickup=pickup is True
        )

    def begin_transfer(self, ticket, route):
        if not isinstance(route, Route):
            raise ValueError("Need a checked physical route.")
        self._permit_motion(ticket, (), False, route)

    def _permit_motion(self, ticket, start, close_jaws, route, *, pickup=False):
        with self.lock:
            if self.closed.is_set() or self.pause_pending or self.scan_permit:
                raise ValueError("Wait for the arm to stop before scanning.")
            now = self.clock()
            self.scan_failure = None
            self.scan_permit = ScanPermit(
                ticket, self.generation, now, 0, start, close_jaws, route, pickup
            )
            self.commands.put(("scan", self.generation, now, ticket))

    def hand_input(self, ticket, action):
        """The owning console may replace one pending stroke, never queue motion."""
        if action not in ("open", "close", "cancel", "watch"):
            return
        with self.lock:
            grip = self.hand_grip
            if (
                not ticket
                or not grip
                or grip.ticket != ticket
                or grip.generation != self.generation
                or self.closed.is_set()
                or self.pause_pending
            ):
                return
            self.hand_watch = self.timer()
            if action != "watch":
                self.hand_command = (action, self.hand_watch)

    def hand_cycle(self, arm, positions, loads, torque, dt, started):
        """Only the serial worker can energize the gripper, after verified release."""
        grip = self.hand_grip
        if self.enabled or self.claw.enabled or self.scan:
            raise ValueError("Another controller is active during hand teaching.")
        grip.verify(torque)
        with self.lock:
            command, self.hand_command = self.hand_command, None
            watch = self.hand_watch
        now = self.timer()
        if grip.generation != self.generation or self.closed.is_set():
            return None
        if now - started >= 0.15 and (grip.powered or command):
            raise ValueError("Stale hand gripper measurements.")
        action = command[0] if command else None
        if now - watch > grip.WATCH_SECONDS or (command and now - command[1] > 0.2):
            action = "cancel"
        current = positions["gripper"]
        goal = grip.step(action, current, loads["gripper"], dt, now)
        if grip.sustained_overload(now):
            arm.release_hand_gripper()
            grip.powered = False
            grip.stop("released", current)
            torque["gripper"] = 0
            self.note("Hand teaching. Gripper released after sustained high load.")
            return None
        if goal is None:
            return None
        if not grip.powered:
            # A tap only seeds the measured position. Verify all six torque
            # bits before taking the first step in the next control cycle.
            current = arm.validate_gripper()
            grip.verify(
                arm.bus.sync_read(
                    "Torque_Enable", list(JOINTS), normalize=False, num_retry=0
                )
            )
        with self.lock:
            interrupted = (
                grip.generation != self.generation
                or self.closed.is_set()
                or self.pause_pending
            )
            superseded = self.hand_command is not None
        if interrupted:
            grip.stop("paused", current)
            return None
        if superseded:
            # Preserve a pending cancellation even if another key arrived
            # while reading the gripper. Never enable on a stale tap.
            if not grip.powered:
                grip.stop("paused", current)
                return None
            goal = grip.stop("paused", current)
        if self.timer() - started >= 0.15:
            raise ValueError("Hand gripper read timed out.")
        if not grip.powered:
            if action not in ("open", "close") or not grip.low <= current <= grip.high:
                raise ValueError("Invalid initial hand gripper position.")
            arm.latch_gripper_and_enable(current)
            grip.powered = True
            grip.target = grip.best = current
            torque.update(
                arm.bus.sync_read(
                    "Torque_Enable", list(JOINTS), normalize=False, num_retry=0
                )
            )
            grip.verify(torque)
            self.note("Hand teaching. Five arm motors relaxed. Gripper powered.")
            return current
        arm.move_gripper(goal)
        return goal

    def refresh_scan(self, ticket, index, *, continuation=None):
        with self.lock:
            # A hold can cancel the permit between two published snapshots.
            # Surface the motor fault instead of misreporting a lost heartbeat.
            if self.scan_failure and self.scan_failure[0] == ticket:
                raise ValueError(self.scan_failure[1])
            now = self.clock()
            permit = require_permit(self.scan_permit, ticket, self.generation, now)
            if continuation is not None:
                if (not isinstance(continuation, Route) or permit.route is None
                        or index != permit.index + 1):
                    raise ValueError("Stale physical transfer update.")
                permit = replace(permit, route=continuation)
            self.scan_permit = replace(permit, seen=now, index=index)

    def scan_guard(self, ticket, started):
        with self.lock:
            if self.closed.is_set() or self.timer() - started >= 0.15:
                raise ValueError("Stale servo data. Calibration stopped.")
            return require_permit(
                self.scan_permit, ticket, self.generation, self.clock()
            )

    def pause(self, reason="operator pause", *, release=False):
        if self.haptics is not None:
            self.haptics.stop(reason)
        with self.lock:
            self.generation += (
                1  # Invalidates queued enables, including one being checked.
            )
            self.pause_pending = (reason, release, self.clock())
            self.scan_permit = None
            self.hand_command = None

    def snapshot(self):
        with self.lock:
            result = deepcopy(self.status)
            result["tuning_requested"] = self.tuning_requested
            result["tuning_pending"] = (
                tuning_values(self.pending_config) if self.pending_config else None
            )
            result["can_reconnect"] = (
                not self.closed.is_set()
                and not result["connected"]
                and not self.thread.is_alive()
            )
            result.update(
                port=self.port,
                mapping_mode=self.config["mapping_mode"],
                alignment_deg_s=self.config["alignment_deg_s"],
                claw_lead_fraction=self.config["claw_lead_fraction"],
                startup_tuning=deepcopy(self.startup_tuning),
            )
            return result

    def tune(self, changes, revision=None):
        """Validate atomically; coalesce slider input and apply at a cycle boundary."""
        with self.lock:
            if self.closed.is_set():
                raise ValueError("Controller is closed")
            if revision is not None and (
                type(revision) is not int or revision != self.tuning_requested
            ):
                raise ValueError(
                    "Settings changed. Review the applied values and try again."
                )
            self.pending_config = apply_values(
                self.pending_config or self.config, changes
            )
            self.tuning_requested += 1
            return self.tuning_requested

    def active_controls(self):
        values = control_values(self.config)
        values["gripper_auto_hold"] = self.claw.auto_hold
        if not self.claw.auto_hold:
            del values["gripper_contact_load"], values["gripper_hold_load"]
        return values

    def configure_claw(self):
        values = self.active_controls()
        self.claw.speed = values["claw_speed_per_s"]
        self.claw.load_limit = values["gripper_max_load"]
        self.claw.load_stops_enabled = values["load_stops_enabled"]
        if self.claw.auto_hold:
            self.claw.grasp.contact_load = values["gripper_contact_load"]
            self.claw.grasp.hold_load = values["gripper_hold_load"]

    def apply_pending_tuning(self):
        with self.lock:
            previous = self.config
            if self.pending_config is None:
                return previous
            self.config, self.pending_config = self.pending_config, None
            self.tuning_applied = self.tuning_requested
            self.configure_claw()
        logging.getLogger("wearable").info(
            "Live tuning applied: %s; dashboard controls: %s",
            tuning_values(self.config),
            self.active_controls(),
        )
        if self.enabled and not self.aligning:
            self.note(
                f"LIVE calibrated URDF following ({self.config['speed_deg_s']:g} deg/s)"
                if self.config["mapping_mode"] == "absolute"
                else f"LIVE relative following ({self.config['speed_deg_s']:g} deg/s)"
            )
        return previous

    def enable_reply(self, request_id, ok, detail):
        """Final outcome of a console enable request."""
        if request_id is None:
            return
        # Publish atomically with the matching enabled, claw and alignment state.
        self.pending_reply = dict(id=request_id, ok=bool(ok), detail=str(detail))

    def note(self, message):
        with self.lock:
            changed = message != self.status["message"]
            self.status["message"] = message
        if changed:
            logging.getLogger("wearable").info("Physical robot: %s", message)

    def checked_packet(self, generation=None, epoch=None):
        now = self.clock()
        with self.lock:
            packet, current_generation = self.packet, self.generation
        if self.closed.is_set():
            raise ValueError("controller is closing")
        if generation is not None and generation != current_generation:
            raise ValueError("operator pause")
        if packet is None or not packet["valid"]:
            raise ValueError(
                packet.get("reason") or "calibrate/recenter the arm first"
                if packet
                else "waiting for wearable readings"
            )
        if "ui_seen" in packet:
            ui_age = now - packet["ui_seen"]
            if not math.isfinite(ui_age) or not 0 <= ui_age < 1.0:
                raise ValueError(
                    f"wearable UI unresponsive ({ui_age * 1000:.0f} ms); following paused"
                )
        # Check the producer heartbeat first. Old samples in an old packet do
        # not prove the serial sensors stopped; the UI may have stalled instead.
        for key, label in (("published", "wearable UI update"), ("seen", "IMU data")):
            age = now - packet[key]
            if not math.isfinite(age) or not 0 <= age < 0.3:
                raise ValueError(
                    f"{label} stale ({age * 1000:.0f} ms); following paused"
                )
        if epoch is not None and packet["epoch"] != epoch:
            raise ValueError(
                "sensor/reference/direction changed; re-enable from the current pose"
            )
        # Short presses belong to the gesture detector. The hold gesture still stops everything.
        if self.clicks.held(now):
            raise ValueError("joystick hold stop")
        if packet["joystick"]["pressed"] and self.clicks.suppressed:
            raise ValueError("Release joystick button before enabling")
        joystick = {**packet["joystick"], "pressed": False}
        self.claw.fresh(joystick, now)
        return {**packet, "joystick": joystick}

    def source_target(self, packet):
        if packet["epoch"] != self.mapping_epoch:
            self.retarget = Retargeter(URDF)
            self.mapping_epoch = packet["epoch"]
        return self.retarget.targets(packet["geometry"], packet["reverse"])

    def pause_motion(self, arm, reason):
        if self.haptics is not None:
            self.haptics.stop(reason)
        scanning = self.scan
        with self.lock:
            grip = self.hand_grip
            self.hand_grip = self.hand_command = None
            if scanning:
                self.scan_failure = (self.scan.ticket, reason)
            self.scan = None
            self.scan_permit = None
        had_control = self.enabled or self.claw.enabled or (grip and grip.powered)
        if grip:
            self.enable_reply(grip.ticket, False, reason)
        if self.wrist_check is not None:
            self.wrist_event = {**self.wrist_event, "state": "paused"}
            self.wrist_check = None
        self.clicks.reset()
        self.enabled = False
        self.aligning = False
        self.alignment = None
        self.claw.pause(reason)
        if scanning:
            arm.hold_enabled(body_only=scanning.grip is None and not isinstance(scanning, TransferDrive))
        elif had_control:
            arm.hold_enabled()
        self.note("PAUSED: " + reason.rstrip(". ") + ". Manual enable required.")

    def cycle(self, arm, dt):
        previous_config = self.apply_pending_tuning()
        self.refresh_input()
        # No cached telemetry may authorize a motion write.
        telemetry_started = self.timer()
        positions = arm.bus.sync_read(
            "Present_Position", list(JOINTS), normalize=False, num_retry=0
        )
        loads = arm.bus.sync_read(
            "Present_Load", list(JOINTS), normalize=False, num_retry=0
        )
        torque = arm.bus.sync_read(
            "Torque_Enable", list(JOINTS), normalize=False, num_retry=0
        )
        read_ms = 1000 * (self.timer() - telemetry_started)
        if dt >= 0.001:
            self.intervals.append(dt)  # Exclude the first, near-zero startup interval.
        loop_hz = len(self.intervals) / sum(self.intervals) if self.intervals else 0.0
        if any(
            set(values) != set(JOINTS)
            or not all(math.isfinite(v) for v in values.values())
            for values in (positions, loads, torque)
        ):
            raise ValueError("invalid robot telemetry")
        with self.lock:
            generation = self.generation
            pause = self.pause_pending
            self.pause_pending = None
        if pause:
            reason, release, requested_at = pause
            self.pause_motion(arm, reason)
            # Only an explicit console Stop requests torque off. Never replay
            # an old release after a new command, a reconnect or a bus stall.
            if release:
                with self.lock:
                    current = generation == self.generation and not self.closed.is_set()
                if current and 0 <= self.clock() - requested_at <= 0.5:
                    torque = arm.release_for_teaching()
                    self.note("Stopped. Torque off on all six motors.")
                else:
                    self.note("Stop expired. Motor release unverified.")
        try:
            input_packet = self.checked_packet()
            can_enable = True
            input_status = "Wearable input LIVE"
        except (ValueError, KeyError, TypeError) as error:
            can_enable = False
            input_status = str(error)
            self.clicks.reset()
        if can_enable:
            with self.lock:
                raw_joystick = dict(self.packet["joystick"])
            gesture = self.clicks.update(
                raw_joystick["pressed"], input_packet["epoch"], self.clock()
            )
            if gesture == "stop":
                self.pause("Joystick stopped motion")
                self.pause_motion(arm, "Joystick stopped motion")
        desired = {}
        if (
            can_enable
            and not self.enabled
            and self.config["mapping_mode"] == "absolute"
        ):
            desired = self.joint_mapping.raw_targets(
                self.source_target(input_packet),
                {n: arm.limits(n) for n in BODY},
                self.config["raw_direction"],
            )
        new_arm = new_claw = False
        while True:
            try:
                command, requested_generation, requested_at, request_id = (
                    self.commands.get_nowait()
                )
            except queue.Empty:
                break
            if requested_generation != generation or self.clock() - requested_at > 0.5:
                self.enable_reply(
                    request_id,
                    False,
                    "Cancelled by Stop/reset before the robot could act; try again.",
                )
                continue
            try:
                if self.scan is not None:
                    raise ValueError("Stop the pose scan first.")
                if self.hand_grip and command != "release_for_teaching":
                    raise ValueError(
                        "Finish hand teaching before enabling another controller."
                    )
                if command == "scan":
                    if self.enabled or self.claw.enabled or self.aligning:
                        raise ValueError("Stop following before calibration.")
                    self.scan_guard(request_id, telemetry_started)
                    check_load(loads, self.config)
                    gripper = arm.validate_gripper()
                    arm.validate_motion()
                    measured = arm.positions()
                    permit = self.scan_guard(request_id, telemetry_started)
                    if permit.close_jaws and abs(loads["gripper"]) >= SCAN_GRIP_CONTACT:
                        raise ValueError("Check the empty gripper before closing.")
                    if any(
                        not arm.limits(n)[0] <= measured[n] <= arm.limits(n)[1]
                        for n in BODY
                    ):
                        raise ValueError("Start pose outside servo limits.")
                    if permit.route is not None:
                        if abs(loads["gripper"]) >= SCAN_GRIP_CONTACT:
                            raise ValueError("Check the empty gripper before transfer.")
                        self.scan = TransferDrive(
                            permit,
                            {**measured, "gripper": gripper},
                            tuple(arm.limits(n) for n in JOINTS),
                            self.config,
                            self.clock(),
                        )
                    else:
                        self.scan = ScanDrive(
                            permit,
                            measured,
                            self.joint_mapping,
                            {n: arm.limits(n) for n in BODY},
                            self.config,
                            self.clock(),
                            grip=(gripper, arm.limits("gripper"))
                            if permit.close_jaws
                            else None,
                        )
                    self.scan_guard(request_id, telemetry_started)
                    arm.latch_and_enable(measured)
                    if permit.close_jaws or permit.route is not None:
                        self.scan_guard(request_id, telemetry_started)
                        arm.latch_gripper_and_enable(gripper)
                    new_arm = True
                    purpose = "Physical transfer" if permit.route is not None else "Calibration"
                    self.note(f"{purpose}. Esc holds the arm.")
                    self.enable_reply(request_id, True, f"{purpose} powered.")
                    continue
                if command == "release_for_teaching":
                    if self.enabled or self.claw.enabled or self.aligning:
                        raise ValueError("Stop following before hand teaching.")
                    # Keyboard input is only accepted after all six releases.
                    arm.validate_motion()
                    arm.validate_gripper()
                    with self.lock:
                        cancelled = (
                            self.closed.is_set() or generation != self.generation
                        )
                    if cancelled or self.clock() - requested_at > 0.5:
                        raise ValueError("Motor release cancelled.")
                    torque = arm.release_for_teaching()
                    with self.lock:
                        self.hand_grip = HandGrip(
                            request_id, generation, arm.limits("gripper")
                        )
                        self.hand_command = None
                        self.hand_watch = -math.inf
                    self.note("Hand teaching. All six motors are relaxed.")
                    self.enable_reply(request_id, True, "Motor release verified.")
                    continue
                packet = self.checked_packet(generation)
                if command == "enable_arm":
                    if self.enabled:
                        self.enable_reply(request_id, True, "Arm already enabled.")
                        continue
                    self.check_arm_load(loads)
                    if self.auto_enable_claw:
                        self.check_claw_load(loads)
                    if (
                        self.clicks.down
                        or self.clicks.raw
                        or any(
                            self.claw.calibration.normalized(
                                packet["joystick"]["x"], packet["joystick"]["y"]
                            ).values()
                        )
                    ):
                        raise ValueError("Release and center the joystick")
                    arm.validate_gripper()
                    arm.validate_motion()
                    measured = arm.positions()
                    packet = self.checked_packet(generation, packet["epoch"])
                    source = self.source_target(packet)
                    self.anchor, self.source_anchor, self.previous = (
                        dict(measured),
                        dict(source),
                        dict(measured),
                    )
                    self.limits = {n: arm.limits(n) for n in BODY}
                    self.aligning = self.config["mapping_mode"] == "absolute"
                    self.alignment_target = self.joint_mapping.raw_targets(
                        source, self.limits, self.config["raw_direction"]
                    )
                    self.alignment = (
                        Alignment(
                            self.alignment_target,
                            measured,
                            self.limits,
                            self.timer(),
                            self.config,
                        )
                        if self.aligning
                        else None
                    )
                    # Validate the final measured pose before the first write.
                    bounded_follow(
                        measured,
                        source,
                        source,
                        measured,
                        measured,
                        self.limits,
                        0,
                        self.config,
                    )
                    self.checked_packet(generation, packet["epoch"])
                    arm.latch_and_enable(measured)
                    self.enabled = True
                    self.active_epoch = packet["epoch"]
                    self.active_generation = generation
                    new_arm = True
                    if self.aligning:
                        self.note(
                            f"ALIGNING to captured URDF pose ({self.config['alignment_deg_s']:g} deg/s). Hold your arm still. Esc holds."
                        )
                    else:
                        self.note(
                            f"LIVE relative following ({self.config['speed_deg_s']:g} deg/s)"
                        )
                    if self.auto_enable_claw and not self.claw.enabled:
                        self.enable_claw_control(arm, loads, generation, packet)
                        new_claw = True
                    if self.auto_enable_claw and self.haptics is not None:
                        self.haptics.enable()
                    self.enable_reply(request_id, True, self.status["message"])
                else:
                    if self.claw.enabled:
                        self.enable_reply(request_id, True, "Claw already enabled.")
                        continue
                    self.enable_claw_control(arm, loads, generation, packet)
                    new_claw = True
                    self.note("Gripper holding. Move joystick Y to take control.")
                    self.enable_reply(request_id, True, self.status["message"])
            except (
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
                ConnectionError,
                OSError,
            ) as error:
                self.pause_motion(arm, f"Enable refused: {error}")
                self.enable_reply(request_id, False, f"Enable refused: {error}")
        targets = {}
        limited = []
        flags = {}
        try:
            if self.hand_grip is not None:
                jaw = self.hand_cycle(
                    arm, positions, loads, torque, dt, telemetry_started
                )
                if jaw is not None:
                    targets["gripper"] = jaw
            # Inspect the same telemetry before issuing any following target.
            # The gripper stays latched until the first deliberate Y input.
            claw_target = None
            was_checking = self.wrist_check is not None or self.claw.impact is not None
            if self.claw.enabled and not new_claw:
                if self.timer() - telemetry_started >= 0.25:
                    raise ValueError("robot telemetry too slow/stale")
                packet = self.checked_packet(self.claw_generation, self.claw_epoch)
                if not torque["gripper"]:
                    raise ValueError("claw torque switched off")
                claw_target = self.claw.step(
                    packet["joystick"],
                    positions["gripper"],
                    loads["gripper"],
                    dt,
                    self.clock(),
                    aligning=self.aligning,
                    sample_time=telemetry_started,
                )
            checking_grip = self.claw.impact is not None
            if checking_grip:
                # Never combine two overload exceptions.
                self.check_arm_load(loads)
                if not self.enabled and not was_checking:
                    arm.hold_enabled()
                claw_target = None
            if self.scan is not None and not new_arm:
                permit = self.scan_guard(self.scan.ticket, telemetry_started)
                if isinstance(self.scan, TransferDrive):
                    self.scan.revise(permit)
                targets = self.scan.step(
                    permit.index, positions, loads, torque, dt, self.clock()
                )
                self.scan_guard(self.scan.ticket, telemetry_started)
                if self.scan.grip_command is not None:
                    arm.move_gripper(self.scan.grip_command)
                    if isinstance(self.scan, TransferDrive) and not self.scan.stroke:
                        # A preload update must not skip this tick's body command.
                        self.scan_guard(self.scan.ticket, telemetry_started)
                        arm.move_raw(targets)
                elif not self.scan.grip or self.scan.grip.ready:
                    arm.move_raw(targets)
            if self.enabled and not new_arm:
                if self.timer() - telemetry_started >= 0.25:
                    raise ValueError("robot telemetry too slow/stale")
                packet = self.checked_packet(self.active_generation, self.active_epoch)
                if not all(torque[n] for n in BODY):
                    raise ValueError("arm torque switched off")
                checking_roll = self.check_follow_load(
                    positions, loads, packet["seen"], telemetry_started
                )
                if checking_roll or checking_grip:
                    desired = {n: positions[n] for n in BODY}
                elif self.config["mapping_mode"] == "relative":
                    source = self.source_target(packet)
                    desired = {
                        n: self.anchor[n]
                        + self.config["raw_direction"][n]
                        * (source[n] - self.source_anchor[n])
                        * TICKS_PER_RADIAN
                        for n in BODY
                    }
                elif self.aligning:
                    desired = dict(self.alignment_target)
                    if self.alignment.update(positions, self.timer()):
                        self.aligning = False
                        self.alignment = None
                        self.note(
                            f"LIVE calibrated URDF following ({self.config['speed_deg_s']:g} deg/s)"
                        )
                else:
                    desired = self.joint_mapping.raw_targets(
                        self.source_target(packet),
                        self.limits,
                        self.config["raw_direction"],
                    )
                motion_config = (
                    {
                        **self.config,
                        "speed_deg_s": self.config["alignment_deg_s"],
                    }
                    if self.aligning
                    else self.config
                )
                # When reducing lead, accept the preceding command under its
                # old bound once, then brake into the new tighter measured bound.
                target = bounded_targets(
                    desired,
                    self.previous,
                    positions,
                    self.limits,
                    dt,
                    motion_config,
                    limited,
                    flags,
                    previous_config,
                )
                self.checked_packet(self.active_generation, self.active_epoch)
                if checking_roll or checking_grip:
                    # Cancel accumulated lead immediately. No following or grip
                    # command is sent while awaiting independent measurements.
                    if not was_checking:
                        arm.hold_enabled()
                    target = desired
                    flags["gripper" if checking_grip else "wrist_roll"] = "LOAD HOLD"
                    claw_target = None
                    if self.claw.enabled:
                        self.claw.previous = positions["gripper"]
                else:
                    arm.move_raw(target)
                self.previous = target
                targets.update(target)
            if claw_target is not None:
                if self.timer() - telemetry_started >= 0.25:
                    raise ValueError("robot telemetry too slow/stale")
                self.checked_packet(self.claw_generation, self.claw_epoch)
                arm.move_gripper(claw_target)
                targets["gripper"] = claw_target
        except (
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            ConnectionError,
            OSError,
        ) as error:
            self.pause_motion(arm, str(error))
            targets = {}
        with self.lock:
            if self.pending_reply is not None:
                self.status["enable_request"] = self.pending_reply
                self.pending_reply = None
            self.status.update(
                sample_time=telemetry_started,
                hand_grip_ticket=self.hand_grip.ticket if self.hand_grip else None,
                hand_grip=self.hand_grip.status(loads["gripper"])
                if self.hand_grip
                else None,
                scan_index=self.scan.index if self.scan is not None else None,
                scan_settled=bool(self.scan and self.scan.settled),
                scan_jaw_goal=round(self.scan.jaw) if isinstance(self.scan, TransferDrive) else None,
                scan_correcting=bool(getattr(self.scan, "trimming", False)),
                scan_trim=(
                    {n: round(v, 2) for n, v in self.scan.trim.items()}
                    if isinstance(self.scan, TransferDrive) and self.scan.route.guard else None
                ),
                scan_closing=bool(
                    self.scan and self.scan.grip and not self.scan.grip.ready
                ),
                raw_limits={n: arm.limits(n) for n in BODY},
                connected=True,
                enabled=self.enabled,
                claw_enabled=self.claw.enabled,
                claw_input=(
                    "off"
                    if not self.claw.enabled
                    else "aligning"
                    if self.aligning
                    else "center"
                    if self.claw.needs_center
                    else "waiting"
                    if self.claw.waiting
                    else "active"
                ),
                can_enable=can_enable,
                seen=self.clock(),
                positions=positions,
                loads=loads,
                wrist_event=self.wrist_event,
                grip_contact=self.claw.last_contact,
                grip_relief=self.claw.relief is not None,
                grip_check=self.claw.impact is not None,
                torque=torque,
                targets=targets,
                loop_hz=loop_hz,
                read_ms=read_ms,
                limited=limited,
                input_status=input_status,
            )
            self.status.update(
                desired=desired,
                flags=flags,
                aligning=self.aligning,
                alignment_progress=self.alignment.detail if self.alignment else "",
            )
            self.status.update(
                tuning=tuning_values(self.config),
                controls=self.active_controls(),
                tuning_applied=self.tuning_applied,
                grasp={**self.claw.grip_status(), "load": abs(loads["gripper"])},
            )
            limits = {n: arm.limits(n) for n in BODY}
            measured_angles = self.joint_mapping.urdf_angles(
                positions, limits, self.config["raw_direction"]
            )
            requested_angles = (
                self.joint_mapping.urdf_angles(
                    desired, limits, self.config["raw_direction"]
                )
                if desired
                else {}
            )
            self.status["matching"] = {
                n: dict(
                    actual_deg=math.degrees(measured_angles[n]),
                    preview_deg=math.degrees(requested_angles[n])
                    if requested_angles
                    else None,
                )
                for n in BODY
            }
        if self.clock() >= self.next_timing_log:
            logging.getLogger("wearable").info(
                "Physical loop %.1f Hz; reads %.1f ms; arm=%s claw=%s; range-limited=%s",
                loop_hz,
                read_ms,
                self.enabled,
                self.claw.enabled,
                limited,
            )
            if self.enabled:
                logging.getLogger("wearable").info(
                    "Physical joints desired=%s sent=%s actual=%s load=%s limiting=%s",
                    {n: round(v) for n, v in desired.items()},
                    {n: round(v) for n, v in targets.items()},
                    positions,
                    loads,
                    flags,
                )
            if self.claw.enabled:
                logging.getLogger("wearable").info(
                    "Physical claw sent=%s actual=%s load=%s grasp=%s",
                    targets.get("gripper"),
                    positions["gripper"],
                    loads["gripper"],
                    self.claw.grip_status()["detail"],
                )
            self.next_timing_log = self.clock() + 10

    def check_follow_load(self, positions, loads, seen, now):
        """True means hold. A pause is always latched until explicit enable."""
        joint = "wrist_roll"
        load = abs(loads[joint])
        limit = self.config["max_load"]
        if self.wrist_check is not None:
            self.check_arm_load(loads)
            age = self.timer() - self.last_wrist_check
            if not 0 < age <= ROLL_CHECK_TIMEOUT or load >= 0.8 * limit:
                raise ValueError(
                    f"wrist_roll load could not clear after {self.wrist_event['peak']:g} "
                    f"raw counts (now {load:g}, {age * 1000:.0f} ms)"
                )
            if seen <= self.wrist_check:
                return True
            self.wrist_check = None
            self.wrist_event = {**self.wrist_event, "state": "cleared", "next": load}
            return False
        if (
            self.config.get("load_stops_enabled", False)
            and not self.aligning
            and not self.status["aligning"]
            # Do not grant a retry when the 5% band exceeds the 10-bit
            # magnitude range. A saturated wrist must stop immediately.
            and limit <= load <= 1.05 * limit <= 1023
            and now - self.last_wrist_check > ROLL_CHECK_COOLDOWN
            and all(abs(loads[n]) < limit for n in BODY if n != joint)
            and 0 < self.timer() - self.status["sample_time"] <= ROLL_CHECK_TIMEOUT
        ):
            previous = self.status["positions"][joint]
            goal = self.previous[joint]
            actual = positions[joint]
            low, high = self.limits[joint]
            margin = math.radians(4) * TICKS_PER_RADIAN
            progress = abs(previous - goal) - abs(actual - goal)
            if progress >= 2 and low + margin < actual < high - margin:
                self.wrist_check = seen
                self.last_wrist_check = now
                self.wrist_event = {"peak": load, "state": "checking"}
                return True
        self.check_arm_load(loads)
        return False

    def check_arm_load(self, loads):
        if self.config.get("load_stops_enabled", False):
            joint = max(BODY, key=lambda name: abs(loads[name]))
            if abs(loads[joint]) >= self.config["max_load"]:
                raise ValueError(
                    f"high arm load: {joint} {abs(loads[joint]):g} >= {self.config['max_load']:g} raw counts"
                )

    def check_claw_load(self, loads):
        if (
            self.claw.load_stops_enabled
            and abs(loads["gripper"]) >= self.claw.load_limit
        ):
            raise ValueError(
                f"high claw load: {abs(loads['gripper']):g} >= {self.claw.load_limit:g} raw counts"
            )

    def enable_claw_control(self, arm, loads, generation, packet):
        """Latch the gripper and start joystick position control; raises on any refusal."""
        self.check_claw_load(loads)
        measured = arm.validate_gripper()
        packet = self.checked_packet(generation, packet["epoch"])
        self.claw.reverse = packet["reverse"]["gripper"]
        self.claw.enable(
            packet["joystick"], measured, arm.limits("gripper"), self.clock()
        )
        self.checked_packet(generation, packet["epoch"])
        arm.latch_gripper_and_enable(measured)
        self.claw_epoch, self.claw_generation = packet["epoch"], generation

    def run(self):
        arm = None
        try:
            arm = self.arm_factory(self.port)
            if not self.connect_arm(arm):
                return
            arm.bus.set_timeout(150)
            outside = arm.validate_observation()
            self.note(
                f"Reading only. {', '.join(outside)} outside motion range."
                if outside else f"{self.port}: connected, read only. Calibrate, then enable arm/claw."
            )
            logging.getLogger("wearable").info(
                "Preview-to-motor degree gains=%s; physical trim degrees=%s; claw travel/s=%.1f",
                self.joint_mapping.degree_gains(
                    {n: arm.limits(n) for n in BODY}, self.config["raw_direction"]
                ),
                self.joint_mapping.trim_deg,
                self.claw.speed,
            )
            previous = self.timer()
            while not self.closed.is_set():
                start = self.timer()
                self.cycle(arm, start - previous)
                previous = start
                # Python 3.12 uses a high-resolution sleep on Windows. Event.wait
                # rounds short waits to coarse scheduler ticks on this machine.
                # At most one configured period (10 ms by default) to shutdown.
                remaining = 1 / self.config["control_hz"] - (self.timer() - start)
                if remaining > 0 and not self.closed.is_set():
                    time.sleep(remaining)
        except Exception as error:
            logging.getLogger("wearable").exception(
                "Physical robot connection/control stopped"
            )
            if "Missing motor IDs:" in str(error):
                self.note(
                    f"OFF: {self.port} opened but expected motors did not reply. Check motor power and bus cable, then Reconnect robot. Details are in runtime.log."
                )
            else:
                self.note(
                    f"OFF: {type(error).__name__}: {error}. Use Reconnect robot after checking the connection."
                )
        finally:
            if self.haptics is not None:
                self.haptics.stop("robot controller stopped")
            scanning = self.scan
            self.scan = self.scan_permit = None
            self.hand_grip = self.hand_command = None
            self.enabled = False
            self.aligning = False
            self.claw.pause("controller stopped")
            self.clicks.reset()
            if arm is not None:
                try:
                    if scanning:
                        arm.hold_enabled(body_only=scanning.grip is None and not isinstance(scanning, TransferDrive))
                    else:
                        arm.hold_enabled()
                except Exception:
                    logging.getLogger("wearable").exception("Could not send robot hold")
                try:
                    arm.close()
                except Exception:
                    logging.getLogger("wearable").exception(
                        "Could not close robot port"
                    )
            with self.lock:
                self.status.update(
                    connected=False,
                    hand_grip=None,
                    hand_grip_ticket=None,
                    enabled=False,
                    claw_enabled=False,
                    claw_input="off",
                    can_enable=False,
                    aligning=False,
                    alignment_progress="",
                    grasp=self.claw.grip_status(),
                )

    def close(self):
        if self.haptics is not None:
            self.haptics.close()
        self.pause("window closed")
        self.closed.set()
        if self.thread.is_alive():
            self.thread.join(timeout=3)
