"""Fixed SO-101 poses for the supervised camera check. No user-supplied goals."""

import math
from dataclasses import dataclass

from .joints import BODY
from .urdf_mapping import TICKS_PER_DEGREE

# SO-101 URDF degrees. The extended pair differs ONLY in wrist roll.
# Roll in the decreasing direction so the fixed pad ends below the moving jaw.
# Keep the later poses on this side of the wrist's observed upper stop too.
POSES = (
    ("Front", (15, 27, 0, 16, 55)),
    ("Near right", (30, 36, 6, 8, 55)),
    ("Low front", (4, 44, 5, 6, 55)),
    ("Left", (-11, 36, 2, 8, 55)),
    ("Forward", (-3, 54, -14, -10, 55)),
    ("Extended", (15, 63, -38, -13, 55)),
    ("Fixed pad down", (15, 63, -38, -13, -35)),
    ("High right", (27, 55, -23, -8, -35)),
    ("High front", (4, 45, -12, 2, -35)),
    ("Left return", (-12, 38, 0, 10, -22)),
    ("Raised", (11, 29, -2, 17, 5)),
    ("Right return", (29, 39, 2, 15, 18)),
    ("Center hold", (15, 34, 5, 8, 55)),
)

MIN_START_ROLL = min(angles[4] for _, angles in POSES) - 4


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
        self.deadline = (
            now + self.config["alignment_stall_s"] + self.span / self.speed * 1.6
        )
        self.progress = 0.0
        self.velocity = 0.0
        self.settled = False
        self.quiet = None
        self.last_progress = now
        self.best_gap = math.inf

    def step(self, index, positions, loads, torque, dt, now):
        if not 0 < dt <= 0.1:
            raise ValueError("Calibration motor feedback stalled.")
        check_load(loads, self.config)
        if index != self.index:
            self.advance(index, now)
        # A scan never inherits PAUL's much larger teleoperation lead.
        # Only consume headroom in the direction of this segment. Gravity
        # error on a stationary shoulder must not arrest a wrist-only roll.
        allowed = 1.0
        gaps = {}
        label = POSES[self.index][0]
        for n in BODY:
            lo, hi = self.limits[n]
            if torque[n] != 1 or not lo <= positions[n] <= hi:
                raise ValueError(f"Lost torque or out of bounds on {n}.")
            lead = 6.0 if n in ("shoulder_lift", "elbow_flex") else 4.5
            lag = (self.previous[n] - positions[n]) / TICKS_PER_DEGREE
            if abs(lag) > lead + 1 or (self.settled and abs(lag) > lead):
                raise ValueError(
                    f"{label} tracking error on {n}: {abs(lag):.1f}° behind command, load {abs(loads[n]):g}."
                )
            delta = self.delta[n] / TICKS_PER_DEGREE
            if delta:
                room = lead - math.copysign(1, delta) * lag
                allowed = min(allowed, max(0.0, room / abs(delta)))
            gaps[n] = abs(self.goals[index][n] - positions[n]) / TICKS_PER_DEGREE
        worst = max(gaps, key=gaps.get)
        gap = gaps[worst]
        tolerance = self.config["alignment_tolerance_deg"]
        # Count encoder progress, never the act of sending more commands.
        if gap < self.best_gap - 0.5 or gap <= tolerance:
            self.best_gap = gap
            self.last_progress = now
        if (
            now > self.deadline
            or now - self.last_progress >= self.config["alignment_stall_s"]
        ):
            reason = "timed out" if now > self.deadline else "stalled"
            raise ValueError(
                f"{label} {reason}. {worst} is {gap:.1f}° from goal, load {abs(loads[worst]):g}. Check the joint and cable."
            )
        if self.progress < 1:
            dt = min(dt, 0.03)
            # Ramp both ends, preserving the checked straight joint path.
            remaining = (1 - self.progress) * self.span
            self.velocity = min(
                self.speed, self.velocity + dt * 30, math.sqrt(60 * remaining)
            )
            step = min(remaining, dt * self.velocity, allowed * self.span)
            self.velocity = step / dt
            self.progress = (
                1.0 if remaining <= step else self.progress + step / self.span
            )
            self.previous = {
                n: self.start[n] + d * self.progress for n, d in self.delta.items()
            }
        if self.progress >= 1 and gap <= tolerance:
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
