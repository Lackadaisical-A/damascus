"""Supervised pick and place on the existing serial worker. No external goals."""

import math
from dataclasses import dataclass

from .joints import BODY, JOINTS
from .pose_scan import ScanDrive


def check_range(values, limits, *, margin=False):
    for name, tick, (lo, hi) in zip(JOINTS, values, limits, strict=True):
        inset = 12 if margin else 0
        if not (math.isfinite(tick) and 0 <= lo + inset <= tick <= hi - inset <= 4095):
            raise ValueError(
                f"{name} outside the transfer range. Check the raised start pose."
            )


@dataclass(frozen=True)
class Route:
    origin: tuple
    goals: tuple
    limits: tuple

    def validate(self, measured, limits, *, continuation=False):
        if limits != self.limits or not 1 <= len(self.goals) <= (
            28 if continuation else 16
        ):
            raise ValueError("Calibration or route changed. Check the path again.")
        check_range(measured, limits)
        check_range(self.origin, limits)
        if max(abs(a - b) for a, b in zip(measured, self.origin, strict=True)) > 12:
            raise ValueError("Arm moved since the physical preview.")
        last = self.origin
        for label, raw in self.goals:
            check_range(raw, limits, margin=True)
            if label in ("Grip", "Release", "Set opening"):
                if last[:5] != raw[:5]:
                    raise ValueError("Do not move the arm during a jaw stroke.")
            elif last[5] != raw[5]:
                raise ValueError("Unexpected gripper command during transfer.")
            last = raw


class TransferDrive(ScanDrive):
    """Reuse the scan's limited-speed, measured-progress joint interpolator.

    Separate the opening, close and release from all body movement. Command
    demonstrated aperture only. Never squeeze further to seek a contact load.
    """

    def __init__(self, permit, measured, limits, config, now):
        route = permit.route
        route.validate(tuple(measured[n] for n in JOINTS), limits)
        self.ticket = permit.ticket
        self.config = config
        self.limits = dict(zip(JOINTS, limits, strict=True))
        self.install(route)
        self.span_ticks = limits[-1][1] - limits[-1][0]
        self.jaw = measured["gripper"]
        self.grip = self.grip_command = None
        self.begin(measured, now)

    def install(self, route):
        self.route = route
        self.labels = [name for name, _ in route.goals]
        self.goals = [dict(zip(BODY, raw[:5], strict=True)) for _, raw in route.goals]
        self.jaws = [raw[5] for _, raw in route.goals]

    def revise(self, permit):
        # Only the serial thread can replace an unexecuted tail, at rest.
        route = permit.route
        if route is self.route:
            return
        cut = self.index + 1
        if (
            not self.settled
            or permit.ticket != self.ticket
            or permit.index != cut
            or route.origin != self.route.origin
            or len(route.goals) <= cut
            or route.goals[:cut] != self.route.goals[:cut]
        ):
            raise ValueError("Transfer changed before the arm settled.")
        route.validate(self.route.origin, self.route.limits, continuation=True)
        self.install(route)

    def advance(self, index, now):
        super().advance(index, now)
        self.stroke = self.labels[index] in ("Set opening", "Grip", "Release")
        self.stroke_end = now + 6
        self.at_jaw = None
        self.waited = 0

    def step(self, index, positions, loads, torque, dt, now):
        check_range(tuple(positions[n] for n in JOINTS), tuple(self.limits.values()))
        if torque["gripper"] != 1:
            raise ValueError("Gripper torque lost.")
        if not abs(loads["gripper"]) < min(self.config["gripper_max_load"], 500):
            raise ValueError("Transfer paused on gripper load. Check the jaws.")
        current = positions["gripper"]
        if abs(current - self.jaw) > 0.040 * self.span_ticks:
            raise ValueError("Gripper stopped tracking its measured opening.")
        # Camera and inference run outside this worker. Allow bounded dwell
        # only AFTER settling. Tracking, load and the watchdog stay live.
        if self.settled and self.index == index:
            self.waited += dt
            if self.waited > 12:
                raise ValueError("Transfer feedback timed out.")
            self.deadline += dt
            self.stroke_end += dt
        body = super().step(index, positions, loads, torque, dt, now)
        if self.stroke:
            goal = self.jaws[index]
            step = min(dt, 0.03) * 0.24 * self.span_ticks
            direction = 1 if goal >= self.jaw else -1
            room = 0.018 * self.span_ticks + direction * (current - self.jaw)
            self.jaw += direction * min(step, abs(goal - self.jaw), max(0, room))
            self.grip_command = self.jaw
            if (
                abs(goal - current) <= 0.019 * self.span_ticks
                and abs(goal - self.jaw) < 1
            ):
                if self.at_jaw is None:
                    self.at_jaw = now
            else:
                self.at_jaw = None
            self.settled = bool(
                self.settled and self.at_jaw is not None and now - self.at_jaw >= 0.2
            )
            if now > self.stroke_end and not self.settled:
                raise ValueError("Gripper could not reach the taught opening.")
        return body
