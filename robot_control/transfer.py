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

    def validate(self, measured, limits):
        if limits != self.limits or not 1 <= len(self.goals) <= 16:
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
        self.labels = [name for name, _ in route.goals]
        self.goals = [dict(zip(BODY, raw[:5], strict=True)) for _, raw in route.goals]
        self.jaws = [raw[5] for _, raw in route.goals]
        self.span_ticks = limits[-1][1] - limits[-1][0]
        self.jaw = measured["gripper"]
        self.grip = self.grip_command = None
        self.begin(measured, now)

    def advance(self, index, now):
        super().advance(index, now)
        self.stroke = self.labels[index] in ("Set opening", "Grip", "Release")
        self.stroke_end = now + 6
        self.at_jaw = None

    def step(self, index, positions, loads, torque, dt, now):
        check_range(tuple(positions[n] for n in JOINTS), tuple(self.limits.values()))
        if torque["gripper"] != 1:
            raise ValueError("Gripper torque lost.")
        if not abs(loads["gripper"]) < min(self.config["gripper_max_load"], 500):
            raise ValueError("Transfer paused on gripper load. Check the jaws.")
        current = positions["gripper"]
        if abs(current - self.jaw) > 0.040 * self.span_ticks:
            raise ValueError("Gripper stopped tracking its measured opening.")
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
