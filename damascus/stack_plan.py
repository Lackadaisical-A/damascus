"""Measured PAUL Stack geometry to an encoder-checked SO-101 route.

Only this module produces waypoints. Coordinates from the client are never
accepted. The preview uses the quantized goals and the same joint interpolation
as TransferDrive, including the fitted shoulder correction.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from robot_control.transfer import Route, check_range, lift_via
from robot_control.joints import BODY

from .encoder import swept_poses
from .policy import BOUNDS, tool
from .scan_tip import geometry
from .simulation import vertical_pose
from .stack_vision import (
    BASE_HEIGHT,
    BORE,
    GUIDE_PEG,
    GUIDE_RING,
    MAX_PEG_REACH,
    MAX_REACH,
    MAX_SURFACE_MM,
    MIN_FORWARD,
    MIN_REACH,
    MIN_SPACING,
    RING_HEIGHT,
    RING_RADIUS,
    SHAFT,
    SUPPORT_RADII,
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
RETRY_LIMIT = 0.020  # one outer radius from the original reviewed pickup
INSERTION = ("Straddle", "Grip", "Lift")
INSERTION_GAP = 0.004
HOVER = ("Approach", "Set opening", "Recenter")
# Same Cartesian budget as the independent, synchronized tip verification.
# It only applies at the high observation pose before the first descent.
HOVER_TIP_BUDGET = 0.008


@dataclass(frozen=True)
class StackLayout:
    ring: tuple
    peg: tuple
    floor: float
    surface_mm: float = 0.0

    @property
    def pickup(self):
        """Local support height for the jaws. Keep camera coordinates and peg fixed."""
        return np.add(self.ring, (0, 0, self.surface_mm * 0.001))

    def check_surface(self, observed):
        if (
            not -2 <= observed <= MAX_SURFACE_MM
            or not -2 <= observed - self.surface_mm <= 1
        ):
            raise ValueError("Local surface changed. Check the pickup height again.")

    @property
    def raised(self):
        return self.ring[2] - self.floor > 0.019

    @property
    def grip_z(self):
        # Fixed and moving tips extend about 6.3 and 5.1 mm past the TCP
        # at closure. Seat the straight faces below the chamfer on both setups.
        # Leave a little extra room for settling on a bare tabletop.
        return 0.013 if self.raised else 0.0134

    @property
    def inside(self):
        return 0.01315

    @property
    def slide(self):
        # The TCP is on the *face* of the fixed finger, not its center.
        # Half the thickness of the STL at the insertion depth goes into
        # the bore on each side of center. The loose ring then slides inward.
        return self.inside - 0.0045

    @property
    def pinch(self):
        return CLOSED

    def held_center(self, tcp):
        """Estimated bottom of the ring from the measured fixed finger."""
        return tcp[:3, 3] + tcp[:3, 0] * self.inside + tcp[:3, 2] * self.grip_z

    @property
    def grasped(self):
        radial = np.subtract(self.ring[:2], [PIVOT_X, 0])
        return self.pickup - np.r_[self.slide * radial / np.linalg.norm(radial), 0]

    @classmethod
    def example(cls, floor, rise=0):
        return cls((*GUIDE_RING, floor + rise), (*GUIDE_PEG, floor), floor)

    def check(self):
        if (
            not np.isfinite([*self.ring, *self.peg, self.floor]).all()
            or not 0 <= self.surface_mm <= MAX_SURFACE_MM
        ):
            raise ValueError("Invalid camera measurement.")
        rise = self.ring[2] - self.floor
        if (rise != 0 and not 0.01999 <= rise <= 0.04001) or abs(
            self.peg[2] - self.floor
        ) > 0.001:
            raise ValueError("Check the ring support and stand heights.")
        if np.linalg.norm(np.subtract(self.ring[:2], self.peg[:2])) < MIN_SPACING:
            raise ValueError("Separate the stand and support.")
        for point, limit in ((self.ring, MAX_REACH), (self.peg, MAX_PEG_REACH)):
            radius = np.linalg.norm(np.subtract(point[:2], [PIVOT_X, 0]))
            if not MIN_REACH <= radius <= limit or point[0] < MIN_FORWARD:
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
    ring, peg, floor = layout.pickup, layout.peg, layout.floor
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


def needs_rise(pose, layout):
    """A stopped empty lift may first rise over the same pickup. No low traverse."""
    gap = check_obstacles(pose, layout, low=True)
    if gap >= TOP + 0.020:
        return False
    center = center_of_grip(pose, layout)
    if (
        gap < 0.065
        or center[2] < layout.pickup[2] + 0.050
        or pose[5] > 4.5
        or tool(pose)[2, 2] > -0.998
        or np.linalg.norm(center[:2] - layout.ring[:2]) > RETRY_LIMIT
    ):
        raise ValueError("Start with the empty jaws at least 100 mm above the table.")
    return True


def check_obstacles(
    pose, layout, *, low=False, insertion=False, label=None, lift_origin=None,
    measured=False,
):
    """Minimum clearance under the complete jaw mesh and above the post."""
    gap = clearance(pose, layout.floor)
    tcp = tool(pose)
    jaw = hull(round(pose[-1])) @ tcp[:3, :3].T + tcp[:3, 3]
    ring, peg = layout.pickup, np.asarray(layout.peg)
    # Lower travel is confined to the vertical entry, stationary jaw
    # stroke and vertical exit at the registered pickup.
    axis = layout.grasped[:2]
    if label == "Lift" and lift_origin is not None:
        # Freeze the measured pinch point once. Do not accumulate tracking
        # error by moving the origin again on subsequent frames.
        if not np.linalg.norm(np.subtract(lift_origin, axis)) <= 0.0035:
            raise ValueError("Lift origin outside the verified grip.")
        axis = lift_origin
    offset = np.linalg.norm(center_of_grip(pose, layout)[:2] - axis)
    at_lip = low and insertion and not layout.raised and tcp[2, 2] < -0.995
    if at_lip and gap < RING_HEIGHT:
        # A servo target contains the correction for gravity and backlash.
        # Its uncorrected FK is not a measurement of where the pads are.
        # Test both poses against the table, stand and pickup footprint.
        if offset > RING_RADIUS:
            raise ValueError("Low jaws outside the ring footprint. Holding.")
        if measured and label == "Straddle":
            # Match the actual open fingertips to the printed wall. During
            # Grip contact with that wall is intentional and the ring slides.
            if min(rim_distances(pose, layout.pickup)) < -0.50:
                raise ValueError("Straddle · A measured pad intersects the rim. Holding.")
        # During extraction there is no stationary rim to enter. Test the low
        # jaw vertices against the table patch sampled around the real ring.
        # Use the same geometry on the encoder reading and the motor target.
        if label == "Lift":
            tips = jaw[jaw[:, 2] < layout.floor + RING_HEIGHT, :2]
            if (
                pose[5] > layout.pinch + 1.0
                or np.any(np.linalg.norm(tips - ring[:2], axis=1) > SUPPORT_RADII[-1])
            ):
                raise ValueError("Lift · Low jaws outside the measured pickup area. Holding.")
    # On bare tables the depth correction belongs to the table itself.
    # There is no second platform underneath the ring.
    local_gap = gap - layout.surface_mm * 0.001
    if at_lip and local_gap < INSERTION_GAP:
        raise ValueError(
            f"Table clearance {1000 * local_gap:.1f} mm at the ring. "
            f"Need {1000 * INSERTION_GAP:.0f} mm. Holding."
        )
    if not at_lip and gap < 0.018:
        if label and insertion and not layout.raised:
            raise ValueError(f"{label} · Wrist tilted away from vertical. Holding.")
        if low:
            raise ValueError(
                "Jaw clearance outside the checked ring entry. Raise the empty arm before checking."
            )
        raise ValueError("Raise the empty arm above the fixtures before checking.")
    # The pickup platform is limited to a 100 mm diameter footprint.
    if layout.raised:
        at_pick = np.linalg.norm(jaw[:, :2] - ring[:2], axis=1) < 0.055
        if np.any(at_pick & (jaw[:, 2] < ring[2] + INSERTION_GAP)):
            raise ValueError("The jaws would skim the raised ring support.")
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
    touch = 8.0
    fraction = np.clip((touch - opening) / (touch - layout.pinch), 0.0, 1.0)
    return layout.pickup + fraction * (layout.grasped - layout.pickup)


def contact_center(pose, layout):
    """Bound the possible slide along the closing direction at the table.

    The loose ring stops against the actual fixed pad. A small longitudinal
    error in the wrist changes the slide, not the wall thickness. Keep the
    observed cross-track coordinate and support height independent of the arm.
    This checks compatibility only. Lift still needs a fresh camera observation.
    """
    axis = tool(pose)[:2, 0]
    axis /= np.linalg.norm(axis)
    delta = center_of_grip(pose, layout)[:2] - layout.grasped[:2]
    correction = float(delta @ axis)
    if abs(correction) > PICKUP_LIMIT:
        raise ValueError("Grip is outside the checked slide along the rim. Holding.")
    where = layout.grasped.copy()
    where[:2] += correction * axis
    return where


def verify_alignment(label, pose, layout, peg):
    """Same physical pad and bore criteria for motor settling and camera confirmation."""
    center = center_of_grip(pose, layout)
    if label in ("Center", "Straddle", "Grip"):
        expected_z = layout.pickup[2] + (0.021 if label == "Center" else 0)
        if abs(center[2] - expected_z) > 0.0025:
            raise ValueError("The measured rim height is off. Holding.")
        if (
            np.linalg.norm(center[:2] - layout.grasped[:2]) > 0.0035
            or tool(pose)[2, 2] > -0.998
        ):
            raise ValueError("Fixed tip missed the center. Holding.")
        if label == "Center":
            return
        # The full wall must fit outside the open finger on entry. After
        # closure check fit at the new location. Depth must still prove lift.
        where = layout.pickup
        if label == "Grip":
            # Even with a plausible final pinch, the open fingers must
            # straddle the originally observed rim before a slide is possible.
            if min(rim_distances([*pose[:5], OPEN], where)) < 1:
                raise ValueError("Cannot confirm entry around the rim. Holding.")
            where = contact_center(pose, layout)
        inside, outside = rim_distances(pose, where)
        if label == "Grip" and 0 <= pose[5] < layout.pinch:
            # The empty jaw may consume the entire preload. Test alignment
            # at first contact. Only camera evidence at Lift can prove a grasp.
            _, outside = rim_distances([*pose[:5], layout.pinch], where)
        if (
            min(inside, outside) < -1.25
            or (label == "Straddle" and min(inside, outside) < 1)
            or (label == "Grip" and abs(inside) > 1.5)
            or (label == "Grip" and abs(outside) > 1.8)
        ):
            raise ValueError(
                f"Cannot confirm rim alignment. Pad gaps {inside:.1f} and "
                f"{outside:.1f} mm. Holding."
            )
    if label in ("Above tip", "Thread"):
        distance = np.linalg.norm(center[:2] - peg[:2])
        if distance > 0.003 or abs(tool(pose)[2, 2]) < 0.998:
            raise ValueError("Bore is not centered over the peg. Holding.")
    if label == "Thread" and abs(center[2] - layout.floor - TOP + 0.002) > 0.002:
        raise ValueError("Check the measured height over the taper. Holding.")


@dataclass(frozen=True)
class StackGuard:
    layout: StackLayout
    encoder: object
    bounds: tuple
    retry_of: "StackGuard | None" = None
    initial_flex: float | None = None

    def check_angles(self, label, pose, *, endpoint=False):
        """Allow a fitted wrist offset at an inward, raised departure only."""
        q = np.deg2rad(pose[:5])
        outside = (q < BOUNDS[0]) | (q > BOUNDS[1]) | ~np.isfinite(q)
        if not outside.any():
            return
        flex = BODY.index("wrist_flex")
        if (
            not endpoint
            and label == "Approach"
            and self.initial_flex is not None
            and self.retry_of is None
            and BOUNDS[1, flex] < q[flex] <= self.initial_flex + 1e-9
        ):
            outside[flex] = False
        if outside.any():
            j = int(outside.argmax())
            raise ValueError(
                f"{label} · {BODY[j]} at {pose[j]:.1f}° outside the SO-101 joint range."
            )

    @property
    def pinch_floor(self):
        low, high = self.bounds
        # The selected demonstrations close to 0.46–0.52% measured. The
        # recorded four-tick following error left the old target at 1.05%.
        # Reserve 0.2% inside calibration even if there is no contact.
        return low + max(1, round((high - low) * 0.002))

    def allows_retry(self, previous, revised, cut):
        """Accept a new insertion zone only at the first checked, closed hover."""
        other = revised.guard
        return (
            self.retry_of is None
            and isinstance(other, StackGuard)
            and other.retry_of is self
            and other.encoder is self.encoder
            and other.bounds == self.bounds
            and other.layout.peg == self.layout.peg
            and other.layout.floor == self.layout.floor
            and other.layout.surface_mm == self.layout.surface_mm
            and other.layout.ring[2] == self.layout.ring[2]
            and np.linalg.norm(np.subtract(other.layout.ring, self.layout.ring))
            <= RETRY_LIMIT
            and previous.goals[cut - 1][0] == "Clear post"
            and tuple(label for label, _ in revised.goals[cut:])
            == tuple(
                label
                for label, _ in previous.goals
                if label not in ("Recenter", "Rise clear")
            )
            and revised.goals[-5:] == previous.goals[-5:]
        )

    def within_goal(self, label, measured, goal):
        """Stop trimming an already usable pose. Never certify a waypoint here."""
        precise = label in ("Center", "Straddle", "Above tip", "Thread")
        limit = 0.004
        actual = decode(measured, self.encoder, self.bounds)
        target = decode(goal, self.encoder, self.bounds)
        angle = 1.0
        # A stationary shoulder can sag a few millimetres under gravity.
        # At the high observation stop check the actual fixture clearance
        # and orientation before relying on the synchronized tip budget.
        if (
            label == "Approach"
            and tool(actual)[2, 2] < -0.998
            and center_of_grip(target, self.layout)[2]
            >= self.layout.floor + CRUISE - 0.001
        ):
            check_obstacles(actual, self.layout)
            limit, angle = HOVER_TIP_BUDGET, 2.0
        if max(abs(a - b) for a, b in zip(actual[:5], target[:5], strict=True)) > angle:
            return False
        if precise:
            # A quantized encoder can stop changing even though the wrist
            # already satisfies the physical acceptance criteria. Do not
            # integrate a second, tighter joint-space correction in that case.
            try:
                verify_alignment(label, actual, self.layout, self.layout.peg)
                check_obstacles(actual, self.layout, low=True, insertion=label in INSERTION, label=label)
            except ValueError:
                return False
            if label == "Straddle":
                # Preserve the cross-track fit required once the jaw closes.
                try:
                    verify_alignment("Grip", [*actual[:5], self.layout.pinch], self.layout, self.layout.peg)
                except ValueError:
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
        self.check_angles(label, pose)
        check_obstacles(
            pose, self.layout, low=label not in HOVER, insertion=label in INSERTION,
            label=label,
        )


def retry_stack(route, index, ring, guidance=None):
    """Compile exactly one fresh approach, including its move from Clear post."""
    guard = route.guard
    if (
        not isinstance(guard, StackGuard)
        or guard.retry_of is not None
        or route.goals[index][0] != "Clear post"
        or not np.isfinite(ring).all()
        or ring[2] != guard.layout.ring[2]
        or np.linalg.norm(np.subtract(ring, guard.layout.ring)) > RETRY_LIMIT
    ):
        raise ValueError("Retry outside the reviewed pickup. Check the path again.")
    scene = replace(guard.layout, ring=tuple(ring))
    hover = route.goals[index][1]
    start = decode(hover, guard.encoder, guard.bounds)
    plan, _ = plan_stack(scene, start, guard.encoder, guard.bounds, guidance=guidance)
    cut = index + 1
    revised = replace(
        route,
        goals=route.goals[:cut] + plan.goals,
        carry_via=plan.carry_via,
        guard=replace(plan.guard, retry_of=guard),
    )
    if (
        plan.origin != hover
        or plan.limits != route.limits
        or not guard.allows_retry(route, revised, cut)
    ):
        raise ValueError("Retry changed the checked start or placement.")
    revised.validate(route.origin, route.limits, continuation=True)
    return scene, revised


def recenter_stack(route, layout, ring, guidance=None):
    """Recheck the remaining sweep from the quantized, open hover.

    The original guard stays on the serial worker. Its table/peg limits
    and low-entry zone still apply, in addition to the new scene checks.
    Neither the camera nor the browser can supply joint goals.
    """
    guard = route.guard
    first = int(route.goals[0][0] == "Rise clear")
    cut = first + 2
    if (
        not isinstance(guard, StackGuard)
        or guard.layout != layout
        or tuple(label for label, _ in route.goals[first:cut]) != HOVER[:2]
        or any(label == "Recenter" for label, _ in route.goals)
        or not np.isfinite(ring).all()
        or ring[2] != layout.ring[2]
        or np.linalg.norm(np.subtract(ring, layout.ring)) > PICKUP_LIMIT
    ):
        raise ValueError("Pickup outside the checked adjustment. Check the path again.")
    scene = replace(layout, ring=tuple(ring))
    hover = route.goals[cut - 1][1]
    start = decode(hover, guard.encoder, guard.bounds)
    plan, _ = plan_stack(scene, start, guard.encoder, guard.bounds, guidance=guidance)
    if (
        plan.origin != hover
        or plan.limits != route.limits
        or plan.goals[0][1] != plan.goals[1][1]
        or plan.goals[-5:] != route.goals[-5:]  # Over peg through Withdraw
    ):
        raise ValueError("Pickup correction changed the approved placement.")
    goals = route.goals[:cut] + (("Recenter", plan.goals[0][1]),) + plan.goals[2:]
    revised = replace(route, goals=goals, carry_via=plan.carry_via)
    revised.validate(route.origin, route.limits, continuation=True)
    return scene, revised


def plan_stack(layout, start, encoder, bounds, *, guidance=None):
    """Return a checked route and preview, with no access to the serial bus."""
    limits = (*encoder.limits, bounds)
    guard = StackGuard(layout, encoder, bounds)
    tight = 100 * (guard.pinch_floor - bounds[0]) / (bounds[1] - bounds[0])
    origin = encoder.raw_pose(start, bounds)
    check_range(origin, limits)
    recovery = needs_rise(start, layout)
    steps = moves(layout, start)
    # EncoderModel.pose includes a vision fit. A relaxed, raised wrist can
    # appear past the URDF stop even while its servo is within the calibrated
    # span. Only the initial inward ramp can inherit that existing discrepancy.
    flex = BODY.index("wrist_flex")
    zero, slope = encoder.affine[flex]
    nominal = (origin[flex] - zero) / slope
    start_flex = math.radians(decode(origin, encoder, bounds)[flex])
    if (
        not recovery
        and encoder.offsets
        and BOUNDS[0, flex] <= nominal <= BOUNDS[1, flex] < start_flex
        and limits[flex][0] + 12 <= origin[flex] <= limits[flex][1] - 12
        and BOUNDS[0, flex] < math.radians(steps[0][1][flex]) < BOUNDS[1, flex]
    ):
        guard = replace(guard, initial_flex=start_flex)
    carry_via = None
    if guidance is not None:
        lower, carry = guidance.project(layout)
        steps = [(name, lower if name == "Lower" else pose) for name, pose in steps]
        carry_via = encoder.raw_pose(carry, bounds)
        check_range(carry_via, limits, margin=True)
    if recovery:
        anchor = center_of_grip(start, layout)
        steps.insert(
            0, ("Rise clear", aligned(layout, anchor, layout.floor + CRUISE, start[5]))
        )
    previous = np.array(start, dtype=float)
    frames, goals = [], []
    ring = layout.pickup
    pickup_z = ring[2]
    holding = False
    minimum = math.inf
    time = 0.0
    for label, target in steps:
        raw = encoder.raw_pose(target, bounds)
        check_range(raw, limits, margin=True)
        goals.append((label, raw))
        q = np.asarray(decode(raw, encoder, bounds))
        via = lift_via(goals, len(goals) - 1)
        if label == "Over peg":
            via = carry_via
        points = [previous]
        if via is not None:
            points.append(np.asarray(decode(via, encoder, bounds)))
        points.append(q)
        span = 0.0
        parts = [previous[None, :]]
        for a, b in zip(points, points[1:]):
            length = max(abs(b - a))
            span += length
            parts.append(swept_poses(a, b, max(2, math.ceil(length)), encoder)[1:])
        segment = np.concatenate(parts)
        for i, pose in enumerate(segment[1:], 1):
            guard.check_angles(label, pose, endpoint=i == len(segment) - 1)
            gap = check_obstacles(
                pose, layout, low=label not in HOVER, insertion=label in INSERTION,
                label=label,
            )
            if label == "Rise clear":
                center = center_of_grip(pose, layout)
                if (
                    gap < 0.064
                    or center[2] < anchor[2] - 0.001
                    or np.linalg.norm(center[:2] - anchor[:2]) > 0.005
                    or tool(pose)[2, 2] > -0.998
                ):
                    raise ValueError(
                        "Cannot rise vertically here. Use a raised empty start."
                    )
            if label in INSERTION and gap < pickup_z - layout.floor + 0.0047:
                raise ValueError("Too little planned clearance under the ring pinch.")
            minimum = min(
                minimum, gap - (layout.surface_mm * 0.001 if label in INSERTION else 0)
            )
            final = i == len(segment) - 1
            if holding or (label == "Grip" and final):
                # The preview shows the rigid rim. Check the tighter commanded
                # pose too, including the empty return after a miss.
                tight_pose = [*pose[:5], tight]
                tight_gap = check_obstacles(
                    tight_pose, layout, low=True, insertion=label in INSERTION, label=label
                )
                if label in INSERTION and tight_gap < pickup_z - layout.floor + 0.0047:
                    raise ValueError("Too little clearance for the tighter pinch.")
                minimum = min(minimum, tight_gap - layout.surface_mm * 0.001)
            if (
                label in ("Lower", "Center", "Straddle")
                and gap < pickup_z - layout.floor + RING_HEIGHT + 0.003
            ) and min(rim_distances(pose, ring)) < -0.50:
                raise ValueError(
                    "The entry would catch the ring. Move it toward its guide."
                )
            if label == "Grip":
                ring = predicted_ring(layout, pose[5])
                if final:
                    # Use the same measured slide model for encoder-quantized
                    # endpoints as for the grip verification on the robot.
                    ring = contact_center(pose, layout)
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
                mesh, n = geometry(pose[5])
                tcp = tool(pose)
                depth = pickup_z + RING_HEIGHT - (mesh[:n] @ tcp[2, :3] + tcp[2, 3])
                bite = [
                    round(float(part.max()) * 1000, 1)
                    for part in (depth[:15000], depth[15000:])
                ]
                if min(bite) < 0.5 * RING_HEIGHT * 1000:
                    raise ValueError("Fingers would only catch the ring lip.")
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
    route = Route(origin, tuple(goals), limits, guard=guard, carry_via=carry_via)
    route.validate(origin, limits)
    return route, {
        "start": list(start),
        "origin": tool(start)[:3, 3].tolist(),
        "frames": frames,
        "ring": layout.pickup.tolist(),
        "surfaceMm": layout.surface_mm,
        "peg": list(layout.peg),
        "reason": "stack",
        "slideMm": round(layout.slide * 1000, 1),
        "insertionMm": bite,
        "riseFirst": recovery,
        "clearanceMm": math.floor(minimum * 10000) / 10,
    }
