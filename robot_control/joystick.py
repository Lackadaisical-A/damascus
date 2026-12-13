"""Bounded position control for the claw; raw acquisition stays on the WROOM."""

import math

from bno085_reader.joystick_calibration import load_calibration
from robot_control.grasp import GraspHold


class JoystickClaw:
    IMPACT_CHECK_S = 0.050

    def __init__(
        self,
        axis="y",
        reverse=False,
        calibration=None,
        speed=0.2,
        max_lead=0.02,
        *,
        auto_hold=False,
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
        if type(auto_hold) is not bool:
            raise ValueError("Gripper auto hold must be on or off")
        self.auto_hold = auto_hold
        self.grasp = GraspHold()
        self.relief = self.impact = None
        self.last_contact = None
        self.status = "Claw OFF. Center the joystick before enabling."
        self.waiting = self.needs_center = False

    def grip_status(self):
        if self.auto_hold:
            return self.grasp.snapshot()
        return {
            "holding": False,
            "detail": "Joystick position control. Automatic grip off.",
        }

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
        self.direction = 0
        self.relief = self.impact = self.last_contact = None
        self.last_impact = -math.inf
        self.resistance = False
        self.grasp.reset()
        self.enabled = True
        endpoints = "0=closed / 4095=open" if self.reverse else "0=open / 4095=closed"
        self.status = f"Claw POSITION: {self.axis.upper()} {endpoints}. Move the stick to take control."

    def pause(self, reason="paused"):
        self.enabled = False
        self.waiting = self.needs_center = False
        self.relief = self.impact = None
        self.grasp.reset()
        self.status = f"Claw PAUSED: {reason}; enable claw position control to resume"

    def step(
        self, sample, measured, load, dt, now, *, aligning=False, sample_time=None
    ):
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
        if (
            (aligning or self.waiting)
            and self.load_stops_enabled
            and abs(load) >= self.load_limit
        ):
            self.load_fault(measured, load, "alignment" if aligning else "startup hold")
        if aligning:
            self.waiting = self.needs_center = True
            return None
        desired = self.calibration.position(
            sample[self.axis], self.low, self.high, self.axis, self.reverse
        )
        if self.waiting:
            middle = (self.low + self.high) / 2
            if desired == middle:
                self.needs_center = False
                return None
            if self.needs_center:
                return None
            # When starting nearly closed, a small 'close' input can still
            # map to an absolute position more open than the current jaw.
            # Wait until the first command would move in the intended direction.
            direction = 1 if desired > middle else -1
            if direction * (desired - measured) < 1:
                return None
            self.waiting = False
            self.previous = measured
        # Sensor freshness uses the producer's clock. Use the serial loop's
        # high-resolution clock for contact and impact durations on Windows.
        return self.position_target(
            desired,
            measured,
            load,
            dt,
            now if sample_time is None else sample_time,
            sample["seen"],
        )

    def load_fault(self, measured, load, state):
        opening = 100 * (measured - self.low) / (self.high - self.low)
        raise ValueError(
            f"high gripper load: {abs(load):g} >= {self.load_limit:g} raw counts "
            f"during {state} at {opening:.0f}% open"
        )

    def check_contact(self, desired, measured, load, now, seen):
        """Cancel closing lead on contact, without treating a spike as a grasp."""
        effort = abs(load)
        high = self.load_stops_enabled and effort >= self.load_limit
        if high:
            # Only a previously commanded close can get contact relief. A
            # fresh joystick deflection cannot excuse an unrelated overload.
            closing = self.direction == -1 and (
                self.previous < measured - 1
                or self.relief is not None
                or self.grasp.since is not None
                or self.grasp.contacted
            )
            if not closing or effort >= 2 * self.load_limit:
                self.load_fault(
                    measured,
                    load,
                    "closing"
                    if closing
                    else "opening"
                    if self.direction == 1
                    else "holding",
                )
            if self.relief is None or effort > self.last_contact["load"]:
                self.last_contact = {
                    "load": effort,
                    "opening": round(
                        100 * (measured - self.low) / (self.high - self.low)
                    ),
                }
            if self.relief is None:
                self.relief = now
            if not 0 <= now - self.relief < self.grasp.CONFIRM_S:
                self.load_fault(measured, load, "sustained closing contact")
            if effort > 1.25 * self.load_limit and self.impact is None:
                if self.grasp.contacted:
                    self.load_fault(measured, load, "established grip")
                if now - self.last_impact < self.grasp.CONFIRM_S:
                    self.load_fault(measured, load, "repeated closing impact")
                # Stop all following while checking a closing impact. Further
                # high samples must never restart either deadline.
                self.impact = (now, seen)
                self.last_impact = now
            self.previous = measured
        if self.impact is not None:
            started, input_seen = self.impact
            if not 0 <= now - started < self.IMPACT_CHECK_S:
                if high:
                    self.load_fault(measured, load, "sustained closing impact")
                raise ValueError(
                    f"gripper impact check timed out at {effort:g} raw counts"
                )
            if effort < 0.8 * self.load_limit and now > started and seen > input_seen:
                self.impact = None
        if (
            not high
            and self.relief is not None
            and (
                desired >= measured
                or self.grasp.contacted
                or now - self.relief >= self.grasp.CONFIRM_S
            )
        ):
            self.relief = None
        return high

    def position_target(self, desired, measured, load, dt, now, seen):
        if (
            not all(math.isfinite(v) for v in (desired, measured, load, dt, now))
            or dt < 0
        ):
            raise ValueError("Invalid gripper telemetry")
        if not self.low <= measured <= self.high:
            raise ValueError("Gripper outside calibrated range")
        desired = max(self.low, min(self.high, desired))
        if self.auto_hold:
            high = self.check_contact(desired, measured, load, now, seen)
        elif self.load_stops_enabled and abs(load) >= self.load_limit:
            self.load_fault(measured, load, "joystick control")
        if self.impact is not None:
            self.previous = measured
            return measured
        travel = self.high - self.low
        # Start a reversal from the measured aperture without unwinding the
        # previous lead first. Use PAUL's full configured speed immediately.
        direction = 1 if desired > measured + 1 else -1 if desired < measured - 1 else 0
        if direction != self.direction:
            self.direction = direction
            self.previous = measured
        step = self.speed * travel * min(dt, 0.1)
        if self.grasp.request is not None and (
            desired > self.grasp.request + 8 or desired > measured + 8
        ):
            self.previous = measured
        target = self.previous + max(-step, min(step, desired - self.previous))
        lead = travel * self.max_lead
        target = min(measured + lead, max(measured - lead, target))
        if not self.auto_hold:
            # Direct control uses only joystick position and travel bounds.
            # Load must never choose a different aperture or latch a grasp.
            self.previous = target
            return target
        self.resistance = direction == -1 and (
            self.relief is not None
            or abs(load) >= self.grasp.contact_load
            or (self.resistance and abs(load) >= self.grasp.hold_load)
        )
        if self.resistance:
            # Shed accumulated lead at the first sign of resistance. Follow
            # the measured gap if the jaws coast beyond the first contact.
            target = min(measured, max(target, measured - self.grasp.STILL_TICKS))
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
        if high:
            target = measured if direction < 0 else max(measured, target)
        self.previous = min(self.high, max(self.low, target))
        return self.previous
