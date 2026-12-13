"""Measured PAUL Stack geometry to an encoder-checked SO-101 route.

Only this module produces waypoints. Coordinates from the client are never
accepted. The preview uses the quantized goals and the same joint interpolation
as TransferDrive, including the fitted shoulder correction.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from robot_control.transfer import Route, check_range

from .encoder import swept_poses
from .policy import BOUNDS, tool
from .scan_tip import geometry
from .simulation import vertical_pose
from .stack_vision import (
    BASE_HEIGHT,
    BORE,
    GUIDE_PEG,
    GUIDE_RING,
    MAX_REACH,
    MIN_FORWARD,
    MIN_REACH,
    MIN_SPACING,
    RING_HEIGHT,
    SHAFT,
    TOP,
)
from .transfer_plan import clearance, decode, hull
from .workspace import PIVOT_X

OPEN = 18.0
CLOSED = 1.65  # approximately 5 mm at the tapered pad tips
CRUISE = 0.128
THREAD = 0.074  # Only the rounded 2 mm of the taper enters before release.
SETTLED = BASE_HEIGHT
PICKUP_LIMIT = 0.003
HOVER = ("Approach", "Set opening", "Recenter")


@dataclass(frozen=True)
class StackLayout:
    ring: tuple
    peg: tuple
    floor: float

    @property
    def raised(self):
        return self.ring[2] - self.floor > 0.019

    @property
    def grip_z(self):
        # The pad origin is above the last 6 mm of the fixed finger.
        return 0.013 if self.raised else 0.0209

    @property
    def inside(self):
        return 0.01315 if self.raised else 0.01375

    @property
    def slide(self):
        # The TCP is on the *face* of the fixed finger, not its center.
        # Half the thickness of the STL at the insertion depth goes into
        # the bore on each side of center. The loose ring then slides inward.
        return self.inside - (0.0045 if self.raised else 0.00325)

    @property
    def pinch(self):
        return CLOSED if self.raised else 1.4

    def held_center(self, tcp):
        """Estimated bottom of the ring from the measured fixed finger."""
        return tcp[:3, 3] + tcp[:3, 0] * self.inside + tcp[:3, 2] * self.grip_z

    @property
    def grasped(self):
        radial = np.subtract(self.ring[:2], [PIVOT_X, 0])
        return (
            np.array(self.ring) - np.r_[self.slide * radial / np.linalg.norm(radial), 0]
        )

    @classmethod
    def example(cls, floor, rise=0):
        return cls((*GUIDE_RING, floor + rise), (*GUIDE_PEG, floor), floor)

    def check(self):
        if not np.isfinite([*self.ring, *self.peg, self.floor]).all():
            raise ValueError("Invalid camera measurement.")
        rise = self.ring[2] - self.floor
        if (rise != 0 and not 0.01999 <= rise <= 0.04001) or abs(
            self.peg[2] - self.floor
        ) > 0.001:
            raise ValueError("Check the ring support and stand heights.")
        if np.linalg.norm(np.subtract(self.ring[:2], self.peg[:2])) < MIN_SPACING:
            raise ValueError("Separate the stand and support.")
        for point in (self.ring, self.peg):
            radius = np.linalg.norm(np.subtract(point[:2], [PIVOT_X, 0]))
            if not MIN_REACH <= radius <= MAX_REACH or point[0] < MIN_FORWARD:
                raise ValueError("Place the ring and stand near their guides.")


def center_of_grip(pose, layout):
    """Bottom center of the bore relative to the fixed pad inside it."""
    return layout.held_center(tool(pose))


def rim_distances(pose, center):
    """Signed clearance at each finger against the printed, chamfered lip.

    The moving finger must approach the *outside*. The fixed finger must
    enter the bore, staying on the inside of that same short arc.
    """
    t = tool(pose)
    mesh, n = geometry(pose[5])
    delta = mesh[:n] @ t[:3, :3].T + (t[:3, 3] - center)
    z = delta[:, 2] * 1000
    r = np.hypot(*delta[:, :2].T) * 1000
    inner = np.interp(z, [0, 2, 17.4, 18], [16, 14, 14, 14.6])
    outer = np.interp(
        z, [0, 1.4, 3.4, 14.8, 15.6, 16.6, 18], [19.5, 20, 18, 18, 18.8, 18.8, 17.6]
    )
    axial = np.maximum(z - 18, -z)
    return np.array(
        [
            np.maximum(axial, inner - r)[:15000].min(),
            np.maximum(axial, r - outer)[15000:].min(),
        ]
    )


def aligned(layout, point, height, opening, back=0):
    """Solve downward IK for the selected side of the bore."""
    xy = np.subtract(point[:2], [PIVOT_X, 0])
    radial = xy / np.linalg.norm(xy)
    target = xy - back * radial
    tip = target + layout.inside * radial
    for _ in range(3):
        pose = vertical_pose(
            -math.degrees(math.atan2(tip[1], tip[0])),
            np.linalg.norm(tip),
            height + layout.grip_z,
            opening,
        )
        if pose is None:
            raise ValueError("A vertical pose is outside joint travel. Use the guides.")
        error = target + [PIVOT_X, 0] - center_of_grip(pose, layout)[:2]
        if np.linalg.norm(error) < 0.00025:
            return list(map(float, pose))
        tip += error
    raise ValueError("Could not center the ring between the pads.")


def moves(layout, initial):
    layout.check()
    ring, peg, floor = layout.ring, layout.peg, layout.floor
    high = floor + CRUISE
    mid = (high + ring[2]) / 2
    # Center the solid tip in the bore. Finish correcting the approach in
    # free space. No lateral sweep inside the ring or arm motion on closure.
    seated = layout.grasped
    hover = aligned(layout, seated, high, initial[5])
    grip = aligned(layout, seated, ring[2], OPEN)
    thread = aligned(layout, peg, floor + THREAD, layout.pinch)
    return [
        ("Approach", hover),
        ("Set opening", [*hover[:5], OPEN]),
        ("Lower", aligned(layout, seated, mid, OPEN)),
        ("Center", aligned(layout, seated, ring[2] + 0.021, OPEN)),
        ("Straddle", grip),
        ("Grip", [*grip[:5], layout.pinch]),
        ("Lift", aligned(layout, seated, mid, layout.pinch)),
        ("Clear post", aligned(layout, seated, high, layout.pinch)),
        ("Over peg", aligned(layout, peg, high, layout.pinch)),
        ("Above tip", aligned(layout, peg, floor + 0.090, layout.pinch)),
        ("Thread", thread),
        ("Release", [*thread[:5], OPEN]),
        ("Withdraw", aligned(layout, peg, high, OPEN)),
    ]


def check_obstacles(pose, layout, *, low=False):
    """Minimum clearance under the complete jaw mesh and above the post."""
    gap = clearance(pose, layout.floor)
    tcp = tool(pose)
    jaw = hull(round(pose[-1])) @ tcp[:3, :3].T + tcp[:3, 3]
    ring, peg = (np.asarray(c) for c in (layout.ring, layout.peg))
    # Away from the pickup keep the standard 18 mm transit clearance.
    # Only a vertical, unraised lip pinch can enter the 12–18 mm band.
    # The measured 10 mm floor interlock stays active throughout.
    at_lip = (
        low
        and not layout.raised
        and np.linalg.norm(center_of_grip(pose, layout)[:2] - layout.grasped[:2])
        < 0.012
        and tcp[2, 2] < -0.995
    )
    if gap < (0.012 if at_lip else 0.018):
        raise ValueError("Raise the empty arm above the fixtures before checking.")
    # The pickup platform is limited to a 100 mm diameter footprint.
    at_pick = np.linalg.norm(jaw[:, :2] - ring[:2], axis=1) < 0.055
    if np.any(at_pick & (jaw[:, 2] < ring[2] + 0.003)):
        raise ValueError("The jaws would skim the ring support.")
    if not low and gap < TOP + 0.020:
        raise ValueError("Start with the empty jaws at least 100 mm above the table.")
    above = jaw[:, 2] - layout.floor
    peg_radius = np.interp(
        above,
        [0, 0.006, 0.012, 0.062, 0.0745, TOP],
        [0.045, 0.045, SHAFT, SHAFT, 0.0031, 0.001],
    )
    at_peg = np.linalg.norm(jaw[:, :2] - peg[:2], axis=1) < peg_radius + 0.004
    if np.any(at_peg & (above < TOP + 0.003)):
        raise ValueError("A jaw would touch the peg.")
    return gap


def predicted_ring(layout, opening):
    """Approximate the free slide for display. Never certify a lift with this."""
    # The swept jaw mesh first touches the outer lip at these openings.
    touch = 8.0 if layout.raised else 8.9
    fraction = np.clip((touch - opening) / (touch - layout.pinch), 0.0, 1.0)
    return np.array(layout.ring) + fraction * (layout.grasped - layout.ring)


@dataclass(frozen=True)
class StackGuard:
    layout: StackLayout
    encoder: object
    bounds: tuple

    def within_goal(self, label, measured, goal):
        """Stop trimming an already usable pose. Never certify a waypoint here."""
        fine = label in ("Recenter", "Center", "Straddle", "Above tip", "Thread")
        limit = 0.00125 if fine else 0.004
        actual = decode(measured, self.encoder, self.bounds)
        target = decode(goal, self.encoder, self.bounds)
        if max(abs(a - b) for a, b in zip(actual[:5], target[:5], strict=True)) > (
            0.45 if fine else 1.0
        ):
            return False
        # Check both points so an orientation error cannot hide at the TCP.
        return bool(
            np.linalg.norm(tool(actual)[:3, 3] - tool(target)[:3, 3]) <= limit
            and np.linalg.norm(
                center_of_grip(actual, self.layout)
                - center_of_grip(target, self.layout)
            )
            <= limit
        )

    def __call__(self, label, raw):
        """Check adjusted motor targets against the same fitted arm and fixtures."""
        pose = decode(raw, self.encoder, self.bounds)
        q = np.deg2rad(pose[:5])
        if np.any(q < BOUNDS[0]) or np.any(q > BOUNDS[1]):
            raise ValueError(f"{label} adjustment would exceed the joint range.")
        check_obstacles(pose, self.layout, low=label not in HOVER)


def recenter_stack(route, layout, ring):
    """Recheck the remaining sweep from the quantized, open hover.

    The original guard stays on the serial worker. Its table/peg limits
    and low-entry zone still apply, in addition to the new scene checks.
    Neither the camera nor the browser can supply joint goals.
    """
    guard = route.guard
    if (
        not isinstance(guard, StackGuard)
        or guard.layout != layout
        or tuple(label for label, _ in route.goals[:2]) != HOVER[:2]
        or any(label == "Recenter" for label, _ in route.goals)
        or not np.isfinite(ring).all()
        or ring[2] != layout.ring[2]
        or np.linalg.norm(np.subtract(ring, layout.ring)) > PICKUP_LIMIT
    ):
        raise ValueError("Pickup outside the checked adjustment. Check the path again.")
    scene = replace(layout, ring=tuple(ring))
    hover = route.goals[1][1]
    start = decode(hover, guard.encoder, guard.bounds)
    plan, _ = plan_stack(scene, start, guard.encoder, guard.bounds)
    if (
        plan.origin != hover
        or plan.limits != route.limits
        or plan.goals[0][1] != plan.goals[1][1]
        or plan.goals[8:] != route.goals[8:]  # Over peg through Withdraw
    ):
        raise ValueError("Pickup correction changed the approved placement.")
    goals = route.goals[:2] + (("Recenter", plan.goals[0][1]),) + plan.goals[2:]
    revised = replace(route, goals=goals)
    revised.validate(route.origin, route.limits, continuation=True)
    return scene, revised


def plan_stack(layout, start, encoder, bounds):
    """Return a checked route and preview, with no access to the serial bus."""
    limits = (*encoder.limits, bounds)
    origin = encoder.raw_pose(start, bounds)
    check_range(origin, limits)
    check_obstacles(start, layout)
    previous = np.array(start, dtype=float)
    frames, goals = [], []
    ring = np.asarray(layout.ring)
    holding = False
    minimum = math.inf
    time = 0.0
    for label, target in moves(layout, start):
        raw = encoder.raw_pose(target, bounds)
        check_range(raw, limits, margin=True)
        goals.append((label, raw))
        q = np.asarray(decode(raw, encoder, bounds))
        span = max(abs(q - previous))
        segment = swept_poses(previous, q, max(2, math.ceil(span)), encoder)
        for i, pose in enumerate(segment[1:], 1):
            if np.any(
                (np.deg2rad(pose[:5]) < BOUNDS[0]) | (np.deg2rad(pose[:5]) > BOUNDS[1])
            ):
                raise ValueError("Pose outside the SO-101 joint range.")
            gap = check_obstacles(pose, layout, low=label not in HOVER)
            minimum = min(minimum, gap)
            final = i == len(segment) - 1
            if (
                label in ("Lower", "Center", "Straddle")
                and gap < layout.ring[2] - layout.floor + RING_HEIGHT + 0.003
            ) and min(rim_distances(pose, ring)) < -0.50:
                raise ValueError(
                    "The entry would catch the ring. Move it toward its guide."
                )
            if label == "Grip":
                ring = predicted_ring(layout, pose[5])
                if min(rim_distances(pose, ring)) < -1:
                    raise ValueError(
                        "The moving finger would snag the rim before closing."
                    )
            if label == "Grip" and final:
                contacts = rim_distances(pose, ring)
                if max(abs(contacts)) > 0.75:
                    raise ValueError(
                        "The pads must pinch the inner and outer rim together."
                    )
                holding = True
            if holding:
                ring = center_of_grip(pose, layout)
                error = np.linalg.norm(ring[:2] - layout.peg[:2])
                if label == "Over peg" and ring[2] < layout.floor + TOP + 0.020:
                    raise ValueError("The carry would clip the post.")
                if (
                    ring[2] < layout.floor + TOP + 0.003
                    and BORE - SHAFT - 0.003 < error < 0.034
                ):
                    raise ValueError("The ring cannot clear the shaft.")
                if label == "Release" and final:
                    if error > 0.002 or abs(ring[2] - layout.floor - THREAD) > 0.002:
                        raise ValueError("The taper is outside the bore at release.")
                    holding = False
            time += (0.32 + span / 24) / (len(segment) - 1)
            if final or i % 3 == 0:
                frames.append(
                    {
                        "pose": pose.tolist(),
                        "xyz": tool(pose)[:3, 3].tolist(),
                        "label": label,
                        "ring": ring.tolist(),
                        "time": time,
                        "holding": holding,
                        "reachable": True,
                    }
                )
        if label == "Release":
            # Free fall along the guide is illustrative. Do not count this
            # as evidence of physical success.
            ring = np.array([*layout.peg[:2], layout.floor + SETTLED])
            time += 0.28
            frames.append(
                {**frames[-1], "time": time, "ring": ring.tolist(), "label": "Settle"}
            )
        previous = q
    route = Route(
        origin, tuple(goals), limits, guard=StackGuard(layout, encoder, bounds)
    )
    route.validate(origin, limits)
    return route, {
        "start": list(start),
        "origin": tool(start)[:3, 3].tolist(),
        "frames": frames,
        "ring": list(layout.ring),
        "peg": list(layout.peg),
        "reason": "stack",
        "slideMm": round(layout.slide * 1000, 1),
        "clearanceMm": int(minimum * 1000),
    }
