"""Bounded position control for the claw; raw acquisition stays on the WROOM."""

import math

from bno085_reader.joystick_calibration import load_calibration
from robot_control.grasp import GraspHold


class JoystickClaw:
    # A center reading arms the input, never a move to the midpoint. Require
    # distinct samples after alignment so one noisy packet cannot take over.
    PICKUP_S = 0.04
    RAMP_S = 0.14

    def __init__(
        self, axis="y", reverse=False, calibration=None, speed=0.2, max_lead=0.02
    ):
        if axis not in ("x", "y"):
            raise ValueError("Joystick axis must be x or y")
        self.axis, self.reverse = axis, reverse
        self.calibration = calibration or load_calibration()
        if (
            any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                for v in (speed, max_lead)
            )
            or not 0 < speed <= 3
            or not 0 < max_lead <= 0.3
        ):
            raise ValueError("Invalid claw speed or lead")
        self.speed = speed  # Fraction of calibrated travel per second.
        self.max_lead = max_lead  # Fraction of travel ahead of measured position.
        self.load_limit = 350  # Raw servo-load counts, not force units.
        self.load_stops_enabled = True
        self.enabled = False
        self.grasp = GraspHold()
        self.status = "Claw OFF. Center the joystick before enabling."
        self.waiting = self.needs_center = False

    def fresh(self, sample, now):
        if not sample["sequence"] or not 0 <= now - sample["seen"] <= 0.3:
            raise ValueError("joystick disconnected/stale")
        if sample["pressed"]:
            raise ValueError("joystick button pressed")
        if any(not 0 <= sample[axis] <= 4095 for axis in ("x", "y")):
            raise ValueError("invalid joystick readings")

    def enable(self, sample, measured, limits, now):
        self.enabled = False
        self.fresh(sample, now)
        if any(self.calibration.normalized(sample["x"], sample["y"]).values()):
            raise ValueError("release joystick to center before enabling")
        low, high = limits
        if not low <= measured <= high or high <= low:
            raise ValueError("gripper position outside saved range")
        self.center, self.epoch = self.calibration.center(self.axis), sample["epoch"]
        self.low, self.high = low, high
        self.previous = measured
        self.waiting = True
        self.needs_center = False
        self.intent = None
        self.direction = 0
        self.ramp = 0.0
        self.grasp.reset()
        self.enabled = True
        endpoints = "0=closed / 4095=open" if self.reverse else "0=open / 4095=closed"
        self.status = f"Claw POSITION: {self.axis.upper()} {endpoints}. Move the stick to take control."

    def pause(self, reason="paused"):
        self.enabled = False
        self.waiting = self.needs_center = False
        self.grasp.reset()
        self.status = f"Claw PAUSED: {reason}; enable claw position control to resume"

    def step(self, sample, measured, load, dt, now, *, aligning=False):
        """None leaves the latched servo goal alone, including during alignment."""
        if not self.enabled:
            raise ValueError("claw control is not enabled")
        self.fresh(sample, now)
        if sample["epoch"] != self.epoch:
            raise ValueError("WROOM restarted/reconnected")
        if not all(math.isfinite(v) for v in (measured, load, dt, now)) or dt < 0:
            raise ValueError("invalid gripper telemetry")
        if not self.low <= measured <= self.high:
            raise ValueError("gripper position outside saved range")
        if self.load_stops_enabled and abs(load) >= self.load_limit:
            state = (
                "alignment"
                if aligning
                else "startup hold"
                if self.waiting
                else (
                    "closing"
                    if self.previous < measured - 1
                    else "opening"
                    if self.previous > measured + 1
                    else "holding"
                )
            )
            opening = 100 * (measured - self.low) / (self.high - self.low)
            raise ValueError(
                f"high gripper load: {abs(load):g} >= {self.load_limit:g} raw counts "
                f"during {state} at {opening:.0f}% open"
            )
        if aligning:
            self.waiting = self.needs_center = True
            self.intent = None
            return None
        desired = self.calibration.position(
            sample[self.axis], self.low, self.high, self.axis, self.reverse
        )
        if self.waiting:
            middle = (self.low + self.high) / 2
            if desired == middle:
                self.needs_center = False
                self.intent = None
                return None
            if self.needs_center:
                return None
            # When starting nearly closed, a small 'close' input can still
            # map to an absolute position more open than the current jaw.
            # Wait until the first command would move in the intended direction.
            direction = 1 if desired > middle else -1
            if (
                abs(desired - middle) < 0.025 * (self.high - self.low)
                or direction * (desired - measured) < 1
            ):
                self.intent = None
                return None
            if self.intent is None or direction != self.intent[0]:
                self.intent = (direction, sample["seen"])
                return None
            if sample["seen"] - self.intent[1] < self.PICKUP_S:
                return None
            self.waiting = False
            self.previous = measured
        return self.position_target(desired, measured, load, dt, now)

    def position_target(self, desired, measured, load, dt, now):
        if not all(math.isfinite(v) for v in (desired, measured, load, dt)) or dt < 0:
            raise ValueError("Invalid gripper telemetry")
        if not self.low <= measured <= self.high:
            raise ValueError("Gripper outside calibrated range")
        if self.load_stops_enabled and abs(load) >= self.load_limit:
            raise ValueError(
                f"high gripper load: {abs(load):g} >= {self.load_limit:g} raw counts"
            )
        desired = max(self.low, min(self.high, desired))
        travel = self.high - self.low
        # Do not spend time blocked on serial setup as a single fast step.
        # Discard accumulated lead on reversals, then ramp back to PAUL Fast.
        elapsed = min(dt, 0.02)
        direction = 1 if desired > measured + 1 else -1 if desired < measured - 1 else 0
        if direction != self.direction:
            self.direction = direction
            self.ramp = 0.0
            self.previous = measured
        self.ramp = min(1.0, self.ramp + elapsed / self.RAMP_S)
        step = self.speed * travel * elapsed * self.ramp
        if self.grasp.request is not None and (
            desired > self.grasp.request + 8 or desired > measured + 8
        ):
            self.previous = measured
        target = self.previous + max(-step, min(step, desired - self.previous))
        # A slow jaw should never accumulate a fifth of a stroke of error.
        lead = travel * min(self.max_lead, 0.035)
        target = min(measured + lead, max(measured - lead, target))
        target = self.grasp.update(
            desired,
            target,
            self.previous,
            measured,
            load,
            (self.low, self.high),
            min(0.1, dt),
            now,
        )
        self.previous = min(self.high, max(self.low, target))
        return self.previous
