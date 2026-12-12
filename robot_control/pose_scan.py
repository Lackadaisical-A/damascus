"""Fixed SO-101 poses for the supervised camera check. No user-supplied goals."""

import math
from dataclasses import dataclass

from .joints import BODY
from .urdf_mapping import TICKS_PER_DEGREE

# SO-101 URDF degrees. The extended pair differs ONLY in wrist roll.
# 55 -> 145 puts the fixed finger higher than the moving jaw on this model.
POSES = (
    ("Front", (15, 27, 0, 16, 55)),
    ("Near right", (30, 36, 6, 8, 55)),
    ("Low front", (4, 44, 5, 6, 55)),
    ("Left", (-11, 36, 2, 8, 55)),
    ("Forward", (-3, 54, -14, -10, 55)),
    ("Extended", (15, 63, -38, -13, 55)),
    ("Fixed pad up", (15, 63, -38, -13, 145)),
    ("High right", (27, 55, -23, -8, 145)),
    ("High front", (4, 45, -12, 2, 145)),
    ("Left return", (-12, 38, 0, 10, 132)),
    ("Raised", (11, 29, -2, 17, 105)),
    ("Right return", (29, 39, 2, 15, 92)),
    ("Center hold", (15, 34, 5, 8, 60)),
)


def targets(mapping, limits, config):
    result = []
    for label, degrees in POSES:
        raw = mapping.raw_targets(
            dict(zip(BODY, map(math.radians, degrees), strict=True)),
            limits,
            config["raw_direction"],
        )
        for name, value in raw.items():
            low, high = limits[name]
            if not low + 4 * TICKS_PER_DEGREE < value < high - 4 * TICKS_PER_DEGREE:
                raise ValueError(f"{label} would exceed the saved {name} range.")
        result.append(raw)
    return result


@dataclass(frozen=True)
class ScanPermit:
    ticket: str
    generation: int
    seen: float
    index: int
    start: tuple


def require_permit(permit, ticket, generation, now):
    if (
        not permit
        or permit.ticket != ticket
        or permit.generation != generation
        or not 0 <= now - permit.seen < 0.32
    ):
        raise ValueError("Calibration stopped. Lost the motion watchdog.")
    return permit


def check_load(loads, config):
    for name in BODY:
        if not abs(loads[name]) < min(600, config["max_load"]):
            raise ValueError(f"High load on {name}. Check the arm and clear the path.")


class ScanDrive:
    """Serial thread only. Interpolate all joints together, hold for each capture."""

    def __init__(self, permit, measured, mapping, limits, config, now):
        self.ticket = permit.ticket
        self.limits = limits
        self.goals = targets(mapping, limits, config)
        self.config = config
        mapped = mapping.urdf_angles(measured, limits, config["raw_direction"])
        if len(permit.start) != len(BODY) or any(
            not abs(math.degrees(mapped[n]) - q) < 1.5
            for n, q in zip(BODY, permit.start)
        ):
            raise ValueError("Arm moved since the path check. Check again.")
        self.previous = {n: measured[n] for n in BODY}
        self.index = -1
        self.settled = False
        self.advance(0, now)

    def advance(self, index, now):
        if (
            index != self.index + 1
            or index >= len(self.goals)
            or (index and not self.settled)
        ):
            raise ValueError("Calibration pose sequence interrupted.")
        self.index = index
        self.start = self.previous.copy()
        self.delta = {n: self.goals[index][n] - self.start[n] for n in BODY}
        self.span = max(abs(d) for d in self.delta.values()) / TICKS_PER_DEGREE
        self.speed = min(
            12.0, self.config["alignment_deg_s"], self.config["speed_deg_s"]
        )
        self.deadline = now + 5 + self.span / self.speed * 1.6
        self.progress = 0.0
        self.velocity = 0.0
        self.settled = False
        self.quiet = None
        self.last_progress = now

    def step(self, index, positions, loads, torque, dt, now):
        if not 0 < dt <= 0.1 or now > self.deadline:
            raise ValueError("Calibration timed out or motor feedback stalled.")
        check_load(loads, self.config)
        if index != self.index:
            self.advance(index, now)
        lag = 0.0
        for n in BODY:
            lo, hi = self.limits[n]
            if torque[n] != 1 or not lo <= positions[n] <= hi:
                raise ValueError(f"Lost torque or out of bounds on {n}.")
            lead = min(
                3.5, self.config["joint_lead_deg"].get(n, self.config["max_lead_deg"])
            )
            lag = max(
                lag, abs(self.previous[n] - positions[n]) / TICKS_PER_DEGREE / lead
            )
        if lag > 1.6 or (self.settled and lag > 1):
            raise ValueError("Arm tracking error during calibration.")
        if not self.settled and now - self.last_progress > 2.5:
            raise ValueError("Arm stalled before reaching a calibration pose.")
        if self.progress < 1:
            dt = min(dt, 0.03)
            # Ramp both ends. Pause the whole segment when any joint lags.
            remaining = (1 - self.progress) * self.span
            self.velocity = min(
                self.speed, self.velocity + dt * 30, math.sqrt(60 * remaining)
            )
            step = min(remaining, dt * self.velocity)
            if lag < 0.9:
                self.progress = (
                    1.0 if remaining <= step else self.progress + step / self.span
                )
                self.previous = {
                    n: self.start[n] + d * self.progress for n, d in self.delta.items()
                }
                self.last_progress = now
            else:
                self.velocity = 0.0
        if self.progress >= 1 and lag <= 0.95:
            if self.quiet is None or any(
                abs(positions[n] - self.quiet[1][n]) > 0.55 * TICKS_PER_DEGREE
                for n in BODY
            ):
                self.quiet = (now, positions.copy())
            self.settled = now - self.quiet[0] >= 0.45
        else:
            self.settled = False
            self.quiet = None
        return self.previous
