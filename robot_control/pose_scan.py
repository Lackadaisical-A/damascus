"""Fixed SO-101 poses for the supervised camera check. No user-supplied goals."""

import math
from dataclasses import dataclass

from .joints import BODY
from .urdf_mapping import TICKS_PER_DEGREE

# Tabletop pass for the parked side rail, in URDF degrees. Visit both
# edges and three heights. Only the extended pair shares a wrist position.
# The encoder path stays fixed even when the camera search is recentered.
POSES = (
    ("Front", (-26, 27, 12, 13, 55)),
    ("Far edge", (-19, 28, 16, 22, 55)),
    ("Back center", (-27, 27, 14, 48, 55)),
    ("Back right", (-43, 26, 14, 48, 55)),
    ("Right edge", (-48, 29, 11, 31, 55)),
    ("Extended", (-41, 43, -17, -2, 55)),
    ("Fixed pad down", (-41, 43, -17, -2, -35)),
    ("Near right", (-47, 40, -3, 14, -35)),
    ("Low center", (-33, 41, -1, 10, -35)),
    ("Left reach", (-29, 37, -5, 11, -22)),
    ("Raised", (-40, 21, 6, 21, 5)),
    ("Center right", (-35, 25, 13, 31, 18)),
    ("Center hold", (-41, 34, 2, 18, 55)),
)

# Command-frame degrees. Only use this route with a matched encoder model.
# Keep the lowest of these five out of the fit as an independent check.
# Leave headroom for the observed pickup-side height error while maintaining
# the full 65 mm clearance check in both nominal and corrected coordinates.
PICKUP_STOPS = (
    ("Pickup inner", (10, 42, 37, -44, 23)),
    ("Pickup center", (16, 45, 35, -47, 24)),
    ("Pickup low", (16, 51, 28, -48, 24)),
    ("Pickup outer", (21, 47, 31, -46, 26)),
    ("Pickup side", (10, 44, 34, -44, 27)),
)
PICKUP_POSES = POSES[:1] + PICKUP_STOPS + POSES[1:]
HOLDOUT = next(i for i, (name, _) in enumerate(PICKUP_POSES) if name == "Pickup low")


def scan_poses(pickup=False):
    return PICKUP_POSES if pickup else POSES


MIN_START_ROLL = min(angles[4] for _, angles in POSES) - 4
# The automated empty-jaw scan has its own limits, independent of how
# the operator controls the gripper while teaching.
SCAN_GRIP_CONTACT = 180
SCAN_GRIP_LIMIT = 350


def targets(mapping, limits, config, *, pickup=False):
    result = []
    for label, degrees in scan_poses(pickup):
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
    close_jaws: bool = False
    route: object | None = None
    pickup: bool = False


def require_permit(permit, ticket, generation, now):
    if (
        not permit
        or permit.ticket != ticket
        or permit.generation != generation
        or not 0 <= now - permit.seen < 0.32
    ):
        raise ValueError("Motion stopped. Lost the motion watchdog.")
    return permit


def check_load(loads, config):
    for name in BODY:
        if not abs(loads[name]) < min(600, config["max_load"]):
            raise ValueError(f"High load on {name}. Check the arm and clear the path.")


class ScanGrip:
    """Close an empty gripper once, then take out closing bias at the measured stop."""

    def __init__(self, position, limits, config, now):
        low, high = limits
        if not 0 <= low < high <= 4095 or not low <= position <= high:
            raise ValueError("Check the saved gripper range.")
        self.low, self.high = limits
        self.span = high - low
        self.target = self.best = position
        self.since = now
        self.deadline = now + 9
        self.contact = SCAN_GRIP_CONTACT
        self.maximum = min(SCAN_GRIP_LIMIT, config["gripper_max_load"])
        self.latched = None
        self.ready = False

    def step(self, position, load, torque, dt, now):
        if torque != 1 or not self.low <= position <= self.high:
            raise ValueError("Lost gripper torque or position outside calibration.")
        if not abs(load) < self.maximum:
            raise ValueError("High gripper load during calibration.")
        opening = (position - self.low) / self.span
        if self.latched is not None:
            if opening > 0.045 or abs(position - self.target) > 0.018 * self.span:
                raise ValueError("Gripper moved away from the closed position.")
            if now - self.latched >= 0.25:
                if abs(load) >= self.contact:
                    raise ValueError("Gripper still under load. Check the empty jaws.")
                self.ready = True
            return None
        if position < self.best - 3:
            self.best, self.since = position, now
        stopped = now - self.since
        if (
            opening <= 0.01
            or (abs(load) >= self.contact and stopped >= 0.12)
            or stopped >= 0.6
        ):
            if opening > 0.035:
                raise ValueError(
                    f"Gripper stopped {opening:.1%} open. Check the empty jaws."
                )
            self.latched = now
            self.target = position
            return position
        if now > self.deadline:
            raise ValueError("Timed out closing the empty gripper.")
        # Decreasing ticks close the jaw. Keep the goal near the encoder,
        # including when normal startup friction briefly raises the load.
        self.target = max(
            self.low,
            position - 0.012 * self.span,
            self.target - min(dt, 0.03) * 0.18 * self.span,
        )
        return self.target


class ScanDrive:
    """Serial thread only. Interpolate all joints together, hold for each capture."""

    def __init__(self, permit, measured, mapping, limits, config, now, *, grip=None):
        self.ticket = permit.ticket
        self.grip = ScanGrip(*grip, config, now) if permit.close_jaws else None
        self.grip_command = None
        self.limits = limits
        self.goals = targets(mapping, limits, config, pickup=permit.pickup)
        self.config = config
        mapped = mapping.urdf_angles(measured, limits, config["raw_direction"])
        if len(permit.start) != len(BODY) or any(
            not abs(math.degrees(mapped[n]) - q) < 1.5
            for n, q in zip(BODY, permit.start)
        ):
            raise ValueError("Arm moved since the path check. Check again.")
        self.labels = [label for label, _ in scan_poses(permit.pickup)]
        self.begin(measured, now)

    def begin(self, measured, now):
        self.previous = {n: measured[n] for n in BODY}
        self.index = -1
        self.settled = False
        self.advance(0, now)

    def start_segment(self, goal):
        """Start a joint ramp without changing the waypoint or its watchdogs."""
        self.start = self.previous.copy()
        self.delta = {n: goal[n] - self.start[n] for n in BODY}
        self.span = max(abs(d) for d in self.delta.values()) / TICKS_PER_DEGREE
        self.progress = 0.0
        self.velocity = 0.0
        self.settled = False
        self.quiet = None

    def segment_speed(self):
        return 12.0

    def advance(self, index, now):
        if (
            index != self.index + 1
            or index >= len(self.goals)
            or (index and not self.settled)
        ):
            raise ValueError("Calibration pose sequence interrupted.")
        self.index = index
        self.start_segment(self.goals[index])
        self.speed = min(
            self.segment_speed(), self.config["alignment_deg_s"], self.config["speed_deg_s"]
        )
        self.deadline = (
            now + self.config["alignment_stall_s"] + self.span / self.speed * 1.6
        )
        self.last_progress = now
        self.best_gap = math.inf

    def commanded(self, name):
        return self.previous[name]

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
        label = self.labels[self.index]
        for n in BODY:
            lo, hi = self.limits[n]
            if torque[n] != 1 or not lo <= positions[n] <= hi:
                raise ValueError(f"Lost torque or out of bounds on {n}.")
            lead = 6.0 if n in ("shoulder_lift", "elbow_flex") else 4.5
            lag = (self.commanded(n) - positions[n]) / TICKS_PER_DEGREE
            if abs(lag) > lead + 1 or (self.settled and abs(lag) > lead):
                raise ValueError(
                    f"{label} tracking error on {n}: {abs(lag):.1f}° behind command, load {abs(loads[n]):g}."
                )
            delta = self.delta[n] / TICKS_PER_DEGREE
            if delta:
                room = lead - math.copysign(1, delta) * lag
                allowed = min(allowed, max(0.0, room / abs(delta)))
            gaps[n] = abs(self.goals[index][n] - positions[n]) / TICKS_PER_DEGREE
        self.grip_command = None
        if self.grip:
            closing = not self.grip.ready
            self.grip_command = self.grip.step(
                positions["gripper"], loads["gripper"], torque["gripper"], dt, now
            )
            if closing:
                self.deadline += dt
                self.last_progress = now
                return self.previous
        worst = max(gaps, key=gaps.get)
        gap = gaps[worst]
        tolerance = self.config["alignment_tolerance_deg"]
        # The fit uses measured angles. Allow steady gravity deflection on
        # the shoulder only, still inside the 6 degree following limit.
        within = all(
            error <= (5.5 if joint == "shoulder_lift" else tolerance)
            for joint, error in gaps.items()
        )
        # Count encoder progress, never the act of sending more commands.
        if gap < self.best_gap - 0.5 or within:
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
        if self.progress >= 1 and within:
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
