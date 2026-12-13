"""Supervised pick and place on the existing serial worker. No external goals."""

import math
from collections import deque
from dataclasses import dataclass
from statistics import median
from typing import Protocol

from .joints import BODY, JOINTS
from .pose_scan import ScanDrive
from .urdf_mapping import TICKS_PER_DEGREE


def check_range(values, limits, *, margin=False):
    for name, tick, (lo, hi) in zip(JOINTS, values, limits, strict=True):
        inset = 12 if margin else 0
        if not (math.isfinite(tick) and 0 <= lo + inset <= tick <= hi - inset <= 4095):
            raise ValueError(
                f"{name} outside the transfer range. Check the raised start pose."
            )


class RouteGuard(Protocol):
    @property
    def pinch_floor(self) -> int: ...
    def __call__(self, label: str, raw: tuple) -> None: ...
    def within_goal(self, label: str, measured: tuple, goal: tuple) -> bool: ...
    def allows_retry(self, previous: "Route", revised: "Route", cut: int) -> bool: ...


@dataclass(frozen=True)
class Route:
    origin: tuple
    goals: tuple
    limits: tuple
    guard: RouteGuard | None = None
    carry_via: tuple | None = None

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
        if self.carry_via is not None:
            check_range(self.carry_via, limits, margin=True)
            if not self.guard or sum(n == "Over peg" for n, _ in self.goals) != 1:
                raise ValueError("Unexpected carry path.")
        for label, raw in self.goals:
            check_range(raw, limits, margin=True)
            if label == "Over peg" and self.carry_via is not None:
                if self.carry_via[5] != raw[5]:
                    raise ValueError("Unexpected gripper command during carry.")
            if label in ("Grip", "Release", "Set opening"):
                if last[:5] != raw[:5]:
                    raise ValueError("Do not move the arm during a jaw stroke.")
            elif last[5] != raw[5]:
                raise ValueError("Unexpected gripper command during transfer.")
            last = raw


def lift_via(goals, index):
    """Retrace the checked final descent with closed jaws before climbing higher."""
    if index < 3 or goals[index][0] != "Lift":
        return None
    entry = goals[index - 3 : index]
    if tuple(label for label, _ in entry) != ("Center", "Straddle", "Grip"):
        return None
    return (*entry[0][1][:5], goals[index][1][5])


class RingPinch:
    """Small position preload on the rim. Present_Load is signed effort, not force."""

    def __init__(self, nominal, floor, span, limit):
        self.nominal = nominal
        self.floor = floor
        self.target = float(nominal)
        self.lead = span * 0.018
        self.limit = limit
        self.still = None

    def update(self, measured, load, dt, now):
        # Approach the contact from the closing direction. Stay below the
        # transfer trip, retain the travel margin, and never chase a slip.
        previous = round(self.target)
        if abs(load) >= self.limit * 0.90 or load < -100:
            self.target = min(self.nominal, self.target + 90 * min(dt, 0.03))
        elif abs(load) < self.limit * 0.80:
            self.target = min(
                self.nominal,
                max(self.floor, measured - self.lead, self.target - 40 * min(dt, 0.03)),
            )
        if self.still is None or round(self.target) != previous:
            self.still = now
        return self.target


class TransferDrive(ScanDrive):
    """Reuse the scan's limited-speed, measured-progress joint interpolator.

    Separate jaw strokes from all body movement. Only the checked ring route
    has a small preload range. Taught transfers keep the recorded aperture.
    """

    def __init__(self, permit, measured, limits, config, now):
        route = permit.route
        route.validate(tuple(measured[n] for n in JOINTS), limits)
        self.ticket = permit.ticket
        self.config = config
        self.limits = dict(zip(JOINTS, limits, strict=True))
        self.trim = {n: 0.0 for n in BODY}
        self.install(route)
        self.span_ticks = limits[-1][1] - limits[-1][0]
        self.jaw = measured["gripper"]
        self.grip = self.grip_command = None
        self.pinch = None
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
            or (
                route.carry_via != self.route.carry_via
                and any(label == "Over peg" for label, _ in route.goals[:cut])
            )
            or (
                route.guard is not self.route.guard
                and (
                    self.route.guard is None
                    or not self.route.guard.allows_retry(self.route, route, cut)
                )
            )
        ):
            raise ValueError("Transfer changed before the arm settled.")
        route.validate(self.route.origin, self.route.limits, continuation=True)
        self.install(route)

    def segment_speed(self):
        # Long, checked transit legs only. Keep entry, lift reversal, threading
        # and all jaw strokes at their existing precision settings.
        if self.route.guard and self.labels[self.index] in (
            "Approach", "Lower", "Clear post", "Over peg"
        ):
            return 18.0
        return super().segment_speed()

    def advance(self, index, now):
        super().advance(index, now)
        via = lift_via(self.route.goals, index) if self.route.guard else None
        if self.labels[index] == "Over peg":
            via = self.route.carry_via
        self.via_pending = via is not None
        self.lift_start = None
        self.lift_elbow = 0.0
        if via is not None:
            self.start_segment(dict(zip(BODY, via[:5], strict=True)))
        self.stroke = self.labels[index] in ("Set opening", "Grip", "Release")
        if self.stroke or self.labels[index] == "Approach":
            self.pinch = None
        self.stroke_end = now + 6
        self.at_jaw = None
        self.waited = 0
        self.at_target = None
        self.last_checked = None
        self.feedback = deque(maxlen=7)
        self.initial_trim = self.trim.copy()
        self.reference_error = {}
        self.awaiting = None
        self.last_estimate = None
        self.still_since = now
        self.trimming = False

    def commanded(self, name):
        # Keep the original, fitted trajectory as the measurement reference.
        # Lead and stall checks still see the actual motor command.
        return self.previous[name] + self.trim[name]

    def follow_shoulder(self, positions, dt):
        """Synchronize the first vertical lift with measured shoulder travel.

        The loaded shoulder can lag the elbow on reversal. Keep the elbow on
        the approved joint segment, advancing only with the shoulder. Ease
        back into the ordinary joint ramp as the tips rise clear of the rim.
        """
        shoulder, elbow = "shoulder_lift", "elbow_flex"
        span = abs(self.delta[elbow])
        if min(span, abs(self.delta[shoulder])) < TICKS_PER_DEGREE:
            return self.progress >= 1.0
        if self.lift_start is None:
            self.lift_start = positions[shoulder]
        traveled = (positions[shoulder] - self.lift_start) / self.delta[shoulder]
        phase = max(0.0, min(1.0, traveled))
        # Limit the phase correction itself. Waiting for every last tick of
        # backlash would push the commanded wrist off-axis the other way.
        blend = max(0.0, min(1.0, (phase - 0.33) / 0.32))
        correction = 0.85 * TICKS_PER_DEGREE * (1.0 - blend) / span
        upper = max(phase, self.progress - correction)
        step = self.speed * TICKS_PER_DEGREE * min(dt, 0.03) / span
        self.lift_elbow = max(
            self.lift_elbow, min(self.progress, upper, self.lift_elbow + step)
        )
        self.previous[elbow] = self.start[elbow] + self.lift_elbow * self.delta[elbow]
        return self.lift_elbow >= 1.0

    def correct(self, positions, loads, dt, now):
        """Reject transient lag. Integrate steady encoder error only at rest.

        This is per-run feed-forward on subsequent moves. The learned offset
        is discarded on hold. Never adjust an arm joint during a jaw stroke.
        """
        if self.stroke or self.progress < 1 or self.settled:
            return
        if self.at_target is None:
            self.at_target = now
        elapsed = now - self.at_target
        self.feedback.append({n: positions[n] for n in BODY})
        if elapsed < 0.16 or len(self.feedback) < self.feedback.maxlen:
            return
        label = self.labels[self.index]
        close = label in ("Straddle", "Thread")
        samples = {n: [p[n] for p in self.feedback] for n in BODY}
        observed = {n: median(v) for n, v in samples.items()}
        errors = {n: self.goals[self.index][n] - observed[n] for n in BODY}

        # A slowly responding joint can lag the last command. Freeze the
        # command, then measure the response before declaring a stall.
        if self.awaiting:
            joint, until = self.awaiting
            self.quiet = None
            if now < until:
                return
            self.awaiting = None
            self.trimming = False
        else:
            joint = None

        # Keep converging while the encoders are moving. Stop integrating
        # once motion levels off inside the task's actual working tolerance.
        measured = (*observed.values(), self.jaws[self.index])
        if self.last_estimate != measured:
            self.still_since = now
            self.last_estimate = measured
            self.close_enough = self.route.guard.within_goal(
                label, measured, self.route.goals[self.index][1]
            )
        if self.close_enough and (
            not self.trimming
            or now - self.still_since >= 0.10
            or label in ("Center", "Straddle", "Above tip", "Thread")
        ):
            # For a precision pose the guard checked the task geometry.
            # Freeze trim while the normal quiet window and fresh frames
            # confirm it. Integrating during that window can cause overshoot.
            self.reference_error.clear()
            self.trimming = False
            return

        if joint is not None:
            initial, _ = self.reference_error[joint]
            if abs(errors[joint]) > 1 and abs(errors[joint]) >= initial - 1:
                raise ValueError(
                    f"{label} · {joint} not responding to correction "
                    f"({abs(errors[joint]) / TICKS_PER_DEGREE:.1f}° from goal, "
                    f"load {abs(loads[joint]):g}). Holding."
                )
            self.reference_error.pop(joint)

        changed = False
        for n in BODY:
            error = errors[n]
            # One encoder tick is about 0.088 degree. Ignore quantization.
            if abs(error) <= 1 or elapsed > 3.4:
                continue
            if not self.trimming and max(samples[n]) - min(samples[n]) > 3:
                continue
            if abs(loads[n]) >= min(400, self.config["max_load"]):
                raise ValueError(f"{label} · {n} loaded during correction. Holding.")
            start = self.initial_trim[n]
            limit = (5.25 if n == "shoulder_lift" else 1.5) * TICKS_PER_DEGREE
            budget = (0.45 if close else 5.25) * TICKS_PER_DEGREE
            step = min(dt, 0.03) * min(3.6 * TICKS_PER_DEGREE, abs(error) * 7)
            proposal = self.trim[n] + math.copysign(step, error)
            # Respect the same lead envelope during both travel and correction.
            lead = (
                6.0 if n in ("shoulder_lift", "elbow_flex") else 4.5
            ) * TICKS_PER_DEGREE
            raw_error = self.previous[n] - positions[n]
            lo = max(-limit, start - budget, -lead - raw_error)
            hi = min(limit, start + budget, lead - raw_error)
            if lo > hi or not lo - 0.5 <= self.trim[n] <= hi + 0.5:
                raise ValueError(f"{label} · {n} correction outside tracking limits.")
            proposal = min(hi, max(lo, proposal))
            if abs(proposal - self.trim[n]) < 0.01:
                continue
            # Do not keep winding up against a joint that did not respond.
            initial, prior = self.reference_error.setdefault(
                n, (abs(error), self.trim[n])
            )
            if abs(proposal - prior) >= 0.85 * TICKS_PER_DEGREE:
                if abs(error) >= initial - 1:
                    self.awaiting = (n, now + 0.25)
                    self.quiet = None
                    self.trimming = True
                    return
                self.reference_error[n] = (abs(error), self.trim[n])
            self.trim[n] = proposal
            changed = True
        if changed:
            self.trimming = True
            self.quiet = None
            self.settled = False
        else:
            self.trimming = False

    def step(self, index, positions, loads, torque, dt, now):
        check_range(tuple(positions[n] for n in JOINTS), tuple(self.limits.values()))
        if torque["gripper"] != 1:
            raise ValueError("Gripper torque lost.")
        limit = min(self.config["gripper_max_load"], 500)
        if not abs(loads["gripper"]) < limit:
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
        if (
            self.route.guard
            and index == self.index
            and self.labels[index] == "Straddle"
            and self.progress < 1
        ):
            # Brake before reaching the rim. Reduce the last two degrees to
            # a crawl so a delayed shoulder response can't build up at entry.
            remaining = (1 - self.progress) * self.span
            self.speed = min(self.speed, max(2.0, 2.0 * (remaining - 1)))
        body = super().step(index, positions, loads, torque, dt, now)
        finished = self.progress >= 1
        if self.via_pending and self.labels[index] == "Lift":
            finished = self.follow_shoulder(positions, dt)
        if self.via_pending and finished:
            # A bend inside a move, never an extra settle, trim or camera check.
            # Keep the measured progress timer and deadline for the whole lift.
            self.via_pending = False
            self.start_segment(self.goals[index])
        if self.route.guard:
            if not self.via_pending:
                self.correct(positions, loads, dt, now)
            body = {n: self.commanded(n) for n in BODY}
        if self.stroke:
            goal = self.jaws[index]
            if self.pinch is None:
                step = min(dt, 0.03) * 0.24 * self.span_ticks
                direction = 1 if goal >= self.jaw else -1
                room = 0.018 * self.span_ticks + direction * (current - self.jaw)
                self.jaw += direction * min(step, abs(goal - self.jaw), max(0, room))
                if (
                    self.route.guard
                    and self.labels[index] == "Grip"
                    and abs(self.jaw - goal) < 0.5
                ):
                    self.pinch = RingPinch(
                        goal, self.route.guard.pinch_floor, self.span_ticks, limit
                    )
            if self.pinch:
                self.jaw = self.pinch.update(current, loads["gripper"], dt, now)
            self.grip_command = self.jaw
            if abs(self.jaw - current) <= 0.019 * self.span_ticks and (
                self.pinch is not None or abs(goal - self.jaw) < 1
            ):
                if self.at_jaw is None:
                    self.at_jaw = now
            else:
                self.at_jaw = None
            self.settled = bool(
                self.settled
                and self.at_jaw is not None
                and now - self.at_jaw >= 0.2
                and (not self.pinch or now - self.pinch.still >= 0.16)
            )
            if now > self.stroke_end and not self.settled:
                raise ValueError("Gripper could not reach the taught opening.")
        elif self.pinch and self.labels[index] in (
            "Lift", "Clear post", "Over peg", "Above tip", "Thread"
        ):
            # Keep the preload loop running from the verified grip through
            # threading. The linkage holds its last position between updates.
            # No extra closure after contact disappears.
            if abs(loads["gripper"]) >= 16:
                adjusted = self.pinch.update(current, loads["gripper"], dt, now)
                if round(adjusted) != round(self.jaw):
                    self.jaw = self.grip_command = adjusted
        if self.route.guard:
            command = (*[round(body[n]) for n in BODY], round(self.jaw))
            check_range(command, self.route.limits)
            # Geometry is fixed for this segment. Avoid repeating mesh work
            # while holding the same checked command for fresh camera frames.
            if command != self.last_checked:
                self.route.guard(self.labels[index], command)
                self.last_checked = command
        return body
