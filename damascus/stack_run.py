"""Supervised PAUL Stack using gripper telemetry during the carry."""

import asyncio
import time
from dataclasses import dataclass, replace
from threading import Event

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from .camera import Registration
from .feedback import jaw_surface, unproject, without_jaws
from .library_api import PRIVATE, console
from .pad_detector import project
from .pad_scan import LateFrame, same_view, sensor_check, stationary
from .policy import tool
from .session import IDLE
from .stack_cad import contour_fit, fit_ring, surfaces
from .stack_plan import (
    HOVER,
    INSERTION,
    PICKUP_LIMIT,
    RETRY_LIMIT,
    StackLayout,
    center_of_grip,
    check_obstacles,
    contact_center,
    needs_rise,
    plan_stack,
    recenter_stack,
    retry_stack,
    verify_alignment,
)
from .stack_vision import BASE_HEIGHT, RING_HEIGHT, UNIT, stand_axis
from .transfer import Transfer

stack_api = APIRouter(prefix="/api/stack")


@dataclass(frozen=True)
class Start:
    pose: list
    cloud: None = None


@dataclass(frozen=True)
class Check:
    stamp: float
    opening: float
    ring: tuple | None = None
    seated: bool = False


class TargetHidden(ValueError):
    """The camera is live, but part of the required scene is not visible."""


class Settling(ValueError):
    """Both targets returned. Wait for the camera's independent stable flag."""


# Only the observation clock gets this allowance. The console, motor,
# sensor freshness and whole-run clocks continue in real time.
OCCLUSION_S = 1.0
REACQUIRE_S = 0.5  # 350 ms steady view at start, or three fresh images at rest.
CARRY = ("Clear post", "Over peg", "Above tip", "Thread")
PICKUP_DEADBAND = 0.001
MAX_SCATTER = 0.0015


class RingContact:
    """Estimate sustained contact from independent SO-101 encoder samples."""

    def __init__(self):
        self.samples = []

    def update(self, state):
        goal = state.get("scan_jaw_goal")
        if goal is None:
            self.samples.clear()
            return None
        stamp = state["sample_time"]
        position = state["positions"]["gripper"]
        load = state["loads"]["gripper"]
        if self.samples and not 0 <= stamp - self.samples[-1][0] < 0.10:
            self.samples.clear()
        if not self.samples or stamp > self.samples[-1][0]:
            self.samples.append((stamp, load, position - goal))
        self.samples = [row for row in self.samples if stamp - row[0] <= 0.30]
        if len(self.samples) < 5 or stamp - self.samples[0][0] < 0.16:
            return False
        # On this gripper an empty lift held 28 counts and four ticks.
        # The visibly successful lift held 36 counts and six ticks.
        # Require a closing effort AND resistance to the commanded position.
        votes = sum(effort >= 32 and gap >= 5 for _, effort, gap in self.samples)
        return votes * 4 >= len(self.samples) * 3


def surface_height(view):
    if "supportPct" in view and "supportOffsetMm" not in view:
        raise TargetHidden("Waiting for depth around the ring.")
    return view.get("supportOffsetMm", 0.0)


def read_layout(frame, floor):
    data = frame.stack
    if not data or not frame.lock_data:
        raise TargetHidden("Waiting for the marker and live targets.")
    if data.get("ambiguousPeg") or data.get("ambiguousRing"):
        raise ValueError("Multiple targets in view. Check the path again.")
    if data.get("carryMode") or data.get("liftedRing") is not None:
        raise ValueError("Set the ring down before checking the pickup.")
    if (
        data.get("ring") is None
        or data.get("peg") is None
        or data.get("supportPct", 100) < 64
    ):
        raise TargetHidden("Waiting for the ring, support and peg to reappear.")
    if data["issues"]:
        raise ValueError(" ".join(data["issues"]))
    if not frame.stable:
        raise Settling("Waiting for the ring and peg to settle.")
    offset = surface_height(data)
    scene = StackLayout(
        tuple(data["ring"]), tuple(data["peg"]), floor, max(0.0, offset)
    )
    scene.check()
    scene.check_surface(offset)
    return scene


def lifted_outline(frame, pose, layout, center, depth, rotation):
    """Corroborate lift when the dark wall returns background depth.

    Require the measured outline to separate from the pickup footprint, with
    visible background at the old location. Never use tracker memory here.
    """
    cad = surfaces()
    view = frame.stack or {}
    if (
        cad is None
        or view.get("ambiguousRing")
        or "ring" in view
        or view.get("carryMode")
    ):
        return False
    if center[2] - layout.pickup[2] < 0.040:
        return False
    tcp = tool(pose)
    part = cad[0][:4096]
    try:
        uv, _ = project(frame.projection, part @ rotation.T + center)
        fingers, _ = project(
            frame.projection, jaw_surface(round(pose[5])) @ tcp[:3, :3].T + tcp[:3, 3]
        )
        original, _ = project(frame.projection, part + layout.pickup)
    except ValueError:
        return False
    if np.linalg.norm(uv.mean(0) - original.mean(0)) < 22:
        return False
    match = contour_fit(frame.color, uv, fingers)
    if match is None or clear_through_grip(frame, pose, layout):
        return False
    # Test a band on the old footprint for actual light tabletop pixels
    # at the expected depth. A shadow, missing data or a prior cannot pass.
    base = layout.pickup + np.column_stack((UNIT * 0.017, np.zeros(len(UNIT))))
    belt, expected = project(frame.projection, base)
    x, y = np.rint(belt).astype(int).T
    if (
        x.min() < 0
        or y.min() < 0
        or x.max() >= depth.shape[1]
        or y.max() >= depth.shape[0]
    ):
        return False
    exposed = (abs(depth[y, x] - expected) < 0.006) & (frame.color[y, x].max(1) > 115)
    return bool(exposed.sum() >= 32)


def carried(frame, pose, layout):
    """Look for a lifted CAD surface after removing both printed fingers."""
    center = center_of_grip(pose, layout)
    uv, _ = project(frame.projection, center + [0, 0, 0.009])
    x, y = np.rint(uv).astype(int)
    if not (40 <= x < 1240 and 40 <= y < 680):
        return False
    depth = without_jaws(frame.images.depth, frame.projection, tool(pose), pose[5])
    v, u = np.mgrid[y - 40 : y + 41, x - 40 : x + 41].reshape(2, -1)
    z = depth[v, u]
    dark = frame.color[v, u].max(axis=1) < 126
    xyz = unproject(frame.projection, u, v, z)
    measured = np.isfinite(z) & (z > 0.09) & (z < 1.7)
    rotation = tool(pose)[:3, :3] @ np.diag([1, -1, -1])
    if fit_ring(xyz[measured], center, rotation):
        return True
    delta = xyz - center
    radius = np.hypot(delta[:, 0], delta[:, 1])
    wall = (
        dark
        & (z > 0.09)
        & (radius > 0.011)
        & (radius < 0.023)
        & (delta[:, 2] > -0.005)
        & (delta[:, 2] < RING_HEIGHT + 0.005)
    )
    # A speck or a single dark stripe near one finger is insufficient.
    if wall.sum() >= 24:
        theta = np.arctan2(delta[wall, 0], delta[wall, 1])
        if len(np.unique(np.floor((theta + np.pi) * 6 / np.pi) % 12)) >= 3:
            return True
    return lifted_outline(frame, pose, layout, center, depth, rotation)


def clear_through_grip(frame, pose, layout):
    """Negative evidence only. Missing depth and foreground occlusion are unknown.

    Probe inside the expected wall, away from the central hole and the peg.
    A clear view of the background through most of it suggests a drop.
    """
    center = center_of_grip(pose, layout)
    band = center + np.column_stack(
        (np.tile(UNIT, (3, 1)) * 0.016, np.repeat([0.0045, 0.009, 0.014], len(UNIT)))
    )
    uv, expected = project(frame.projection, band)
    x, y = np.rint(uv).astype(int).T
    depth = frame.images.depth
    if (
        x.min() < 0
        or y.min() < 0
        or x.max() >= depth.shape[1]
        or y.max() >= depth.shape[0]
    ):
        raise ValueError("Grip left the camera view. Holding.")
    seen = depth[y, x]
    # Fingers can hide almost half the circumference when over the stand.
    # Ignore nearer occluders, but still require 24 clear rays on two bands.
    visible = np.isfinite(seen) & (seen >= expected - 0.022) & (seen < 1.7)
    through = visible & (seen > expected + 0.025)
    # Very dark plastic can return table depth. Require visible background
    # across the wall too, so a few bad returns cannot declare a drop.
    clear = through & (frame.color[y, x].max(axis=1) >= 126)
    votes = clear.reshape(3, -1).sum(axis=1)
    required = np.maximum(24, 0.65 * visible.reshape(3, -1).sum(axis=1))
    return bool((votes >= required).sum() >= 2)


def on_stand(frame, pose, layout):
    """After withdrawal, look for a measured raised rim around the live post."""
    view = frame.stack or {}
    peg = view.get("peg")
    if (
        not frame.lock_data
        or view.get("carryMode")
        or view.get("ambiguousPeg")
        or peg is None
        or not np.linalg.norm(np.subtract(peg, layout.peg)) <= 0.003
    ):
        return False
    center = np.add(peg, [0, 0, BASE_HEIGHT])
    uv, _ = project(frame.projection, center + [0, 0, RING_HEIGHT / 2])
    x, y = np.rint(uv).astype(int)
    if not (40 <= x < 1240 and 40 <= y < 680):
        return False
    depth = without_jaws(frame.images.depth, frame.projection, tool(pose), pose[5])
    v, u = np.mgrid[y - 40 : y + 41, x - 40 : x + 41].reshape(2, -1)
    z = depth[v, u]
    delta = unproject(frame.projection, u, v, z) - center
    radius = np.linalg.norm(delta[:, :2], axis=1)
    wall = (
        (z > 0.09)
        & (radius > 0.013)
        & (radius < 0.021)
        & (delta[:, 2] > 0.008)
        & (delta[:, 2] < RING_HEIGHT + 0.004)
        & (frame.color[v, u].max(axis=1) < 126)
    )
    if wall.sum() < 35:
        return False
    theta = np.arctan2(delta[wall, 0], delta[wall, 1])
    sectors = np.floor((theta + np.pi) * 6 / np.pi).astype(int) % 12
    return bool(np.count_nonzero(np.bincount(sectors) >= 3) >= 6)


def verify_waypoint(label, frame, pose, layout, *, lifted=False, contact=None):
    """Check pickup contact and the live stand. A mask cannot veto motor contact."""
    view = frame.stack or {}
    peg = view.get("peg")
    if (
        label in ("Over peg", "Above tip", "Thread")
        and peg is None
        and frame.lock_data
        and not view.get("ambiguousPeg")
    ):
        # If even one camera frame lost the track, search the last checked
        # position again. A prior alone is never evidence of a visible post.
        transform, depth, k, floor = frame.lock_data
        depth = without_jaws(depth, frame.projection, tool(pose), pose[5])
        fit = stand_axis(frame.color, depth, k, transform, floor, layout.peg)
        if fit is not None:
            peg = fit[0]
    if label in HOVER or label == "Lift" or label in CARRY:
        if view.get("ambiguousPeg"):
            raise ValueError("Several possible pegs. Holding.")
        if peg is None:
            raise TargetHidden("Cannot see the peg. Holding.")
        if not np.linalg.norm(np.subtract(peg, layout.peg)) <= 0.003:
            raise ValueError("Peg moved. Holding.")
    if label in HOVER:
        if (
            view.get("ambiguousRing")
            or view.get("carryMode")
            or view.get("liftedRing") is not None
        ):
            raise ValueError("Pickup changed. Check the ring on its support.")
        if view.get("ring") is None:
            raise TargetHidden("Cannot confirm the ring opening and rim. Holding.")
        if view.get("supportPct", 100) < 64:
            raise TargetHidden("Cannot confirm the surface around the ring. Holding.")
        layout.check_surface(surface_height(view))
        drift = np.linalg.norm(np.subtract(view["ring"], layout.ring))
        if not drift <= PICKUP_LIMIT or view["ring"][2] != layout.ring[2]:
            raise ValueError(
                f"Ring center is {drift * 1000:.1f} mm from the checked pickup. "
                "Holding. Check the path again."
            )
    verify_alignment(label, pose, layout, peg)
    if label in CARRY and not lifted and contact is None:
        raise ValueError("Lift was never verified. Holding.")
    if (label == "Lift" or label in CARRY) and contact is None:
        if (
            "ring" in view
            and min(
                np.linalg.norm(np.subtract(view["ring"], p))
                for p in (layout.ring, layout.grasped)
            )
            < 0.008
        ):
            raise ValueError("The ring is still at pickup. Holding.")
        if label == "Lift" and (
            view.get("carryMode") or not carried(frame, pose, layout)
        ):
            raise TargetHidden("Cannot verify the ring between the jaws. Holding.")


class StackTransfer(Transfer):
    """Share the physical worker, console heartbeat and torque controls."""

    needs_policy = False
    run_once = True

    def __init__(self, session):
        self.guidance = None
        self.context_ids = []
        self.layout = read_layout(sensor_check(session.rig), session.workspace.z)
        self.reviewed = self.layout
        self.grasp_opening = None
        self.lift_origin = None
        self.contact = RingContact()
        self.motor_carry = False
        super().__init__(session, Start(list(session.rig.pose)))

    def finish(self, session, reason):
        if session.rig:
            session.rig.camera.stack_carry = None
        super().finish(session, reason)

    def check_clearance(self, pose, label):
        # All other transfers retain the general floor stop. A ring entry
        # has its own vertical corridor, jaw mesh and support checks.
        check_obstacles(
            pose,
            self.layout,
            low=True,
            insertion=label in INSERTION,
            label=label,
            lift_origin=self.lift_origin,
            measured=True,
        )

    def missed_ring(self, frame, pose, load, *, high):
        """Only a fresh grounded target and empty jaws can trigger another pick."""
        view = frame.stack or {}
        if not high and view.get("ring") is None:
            return None
        if high and view.get("ring") is None:
            raise TargetHidden("Need a clear ring on the table before retrying.")
        if (
            not abs(load) < 100
            or not frame.lock_data
            or view.get("carryMode")
            or view.get("ambiguousRing")
            or view.get("liftedRing") is not None
            or view.get("ambiguousPeg")
            or view.get("peg") is None
            or view.get("ringFit", 0) < 70
            or view.get("supportPct", 0) < 64
            or "supportOffsetMm" not in view
            or carried(frame, pose, self.layout)
        ):
            raise TargetHidden("Cannot distinguish a missed pickup from a held ring.")
        # Refit only the pickup. The original checked peg remains the goal.
        # A sub-mm variation at its reach boundary must never move that goal.
        self.layout.check_surface(surface_height(view))
        scene = replace(self.reviewed, ring=tuple(view["ring"]))
        scene.check()
        if (
            scene.ring[2] != self.layout.ring[2]
            or np.linalg.norm(np.subtract(scene.ring, self.reviewed.ring)) > RETRY_LIMIT
            or not np.linalg.norm(np.subtract(view["peg"], self.reviewed.peg))
            <= PICKUP_LIMIT
        ):
            raise ValueError(
                "Ring or peg moved beyond the retry area. Check the path again."
            )
        if high and not clear_through_grip(frame, pose, self.layout):
            raise TargetHidden("Cannot confirm empty jaws above the ring. Holding.")
        return scene.ring

    def check_start(self, session):
        frame = self.check_view(session)
        rig = session.rig
        if (
            not stationary(rig)
            or max(abs(np.subtract(self.start.pose, rig.pose))) > 0.85
        ):
            raise ValueError("Arm moved. Check the path again.")
        self.check_rest(rig)
        if needs_rise(rig.pose, self.layout) and (
            carried(frame, rig.pose, self.layout)
            or not clear_through_grip(frame, rig.pose, self.layout)
        ):
            raise TargetHidden(
                "Need empty jaws for the initial rise. Use a raised start."
            )
        # A visible change is still a change if the other part is hidden.
        view = frame.stack or {}
        for name, expected in (("ring", self.layout.ring), ("peg", self.layout.peg)):
            if (
                view.get(name) is not None
                and np.linalg.norm(np.subtract(view[name], expected)) > 0.0025
            ):
                raise ValueError(f"{name.title()} moved. Check the path again.")
        measured = read_layout(frame, self.workspace.z)
        self.layout.check_surface(surface_height(view))
        return measured

    def reset_check(self):
        super().reset_check()
        self.observation_log = {}
        self.late_since = None
        self.querying = False
        self.decision = None
        self.hidden_since = None
        self.recover_until = 0.0
        self.empty_views = 0
        self.verify_pose = self.unsteady = None
        self.settle_time = 0.0

    def settling(self, session, label, pose, target, settled, frame):
        """A small encoder shift invalidates camera samples, not the entire take."""
        if self.since is None:
            if settled:
                self.verify_pose = tuple(pose)
            return False
        if settled and self.unsteady is None:
            return False
        if self.unsteady is None:
            self.unsteady = session.now
        elapsed = session.now - self.unsteady
        actual = tool(pose)[:3, 3]
        shift = np.linalg.norm(actual - tool(self.verify_pose)[:3, 3])
        self.diagnostic["settlingMm"] = round(float(shift) * 1000, 2)
        if (
            self.settle_time + elapsed > 1.6
            or max(abs(np.subtract(pose[:5], self.verify_pose[:5]))) > 1.0
            or not shift <= 0.005
            or not np.linalg.norm(actual - tool(target)[:3, 3]) <= 0.008
        ):
            raise ValueError(f"{label} · Arm drifted or did not settle. Holding.")
        self.readings.clear()
        self.frame_seen = frame.stamp
        if settled:
            self.settle_time += elapsed
            self.since += elapsed
            self.unsteady = None
        session.message = f"{label} · Settling for fresh depth · Pause or Esc to hold"
        session.rig.robot.refresh_scan(self.ticket, self.index)
        return True

    def stable_center(self):
        points = np.array([reading.ring for reading in self.readings])
        center = np.median(points, axis=0)
        if np.max(np.linalg.norm(points - center, axis=1)) > MAX_SCATTER:
            self.reason = "Ring centers disagree. Holding above the pickup."
            self.readings.clear()
            return None
        return center

    def check_pickup(self, session, label):
        """Use fresh, consistent camera centers only while high above the ring."""
        center = self.stable_center()
        if center is None:
            return False
        delta = center - self.layout.ring
        self.diagnostic["cameraMinusRingMm"] = np.round(delta * 1000, 2).tolist()
        if self.tries == 2 or label == "Recenter" or self.proposed:
            candidate = self.proposed[0] if self.proposed else self.layout
            if np.linalg.norm(center - candidate.ring) > MAX_SCATTER:
                raise ValueError("Ring moved during correction. Check the path again.")
            return True
        if label != "Set opening" or np.linalg.norm(delta) <= PICKUP_DEADBAND:
            return True
        if (
            self.index != 1 + int(self.route.goals[0][0] == "Rise clear")
            or self.layout is not self.reviewed
        ):
            raise ValueError("Only one correction is allowed at the open hover.")
        self.reference_reading = tuple(session.rig.pose)
        self.job = session.pool.submit(
            recenter_stack, self.route, self.layout, tuple(center), self.guidance
        )
        self.readings.clear()
        return False

    def check_miss(self, session, label):
        center = self.stable_center()
        if center is None:
            return False
        self.diagnostic.update(
            missedRing=center.tolist(), gripEmpty=label == "Clear post"
        )
        if self.tries >= 2:
            raise ValueError("Ring still on the table after two attempts. Holding.")
        if label == "Lift":
            # No lateral motion or opening. Only advance to the already
            # checked closed hover, then independently recheck both objects.
            self.lift = "miss"
            self.missed_center = center
            return True
        if label != "Clear post" or self.lift != "miss":
            raise ValueError("Unexpected retry waypoint. Holding.")
        expected = self.proposed[0].ring if self.proposed else self.missed_center
        if np.linalg.norm(center - expected) > (
            MAX_SCATTER if self.proposed else PICKUP_LIMIT
        ):
            raise ValueError("Ring shifted while checking the miss. Holding.")
        if self.proposed:
            return True
        self.reference_reading = tuple(session.rig.pose)
        self.job = session.pool.submit(
            retry_stack, self.route, self.index, tuple(center), self.guidance
        )
        self.readings.clear()
        return False

    def advance(self, session, label):
        rig = session.rig
        miss = label in ("Lift", "Clear post") and self.readings[-1].ring is not None
        if (label in HOVER and not self.check_pickup(session, label)) or (
            miss and not self.check_miss(session, label)
        ):
            rig.robot.refresh_scan(self.ticket, self.index)
            return
        if (
            self.guidance
            and not miss
            and not self.proposed
            and label in ("Set opening", "Recenter", "Straddle", "Clear post", "Thread")
            and not self.decision
        ):
            from .ring_inference import update

            self.reference_reading = tuple(rig.pose)
            self.querying = True
            self.queries += 1
            self.job = session.pool.submit(
                update,
                session.policy,
                self.samples,
                self.guidance,
                self.route,
                self.index,
                self.layout,
                self.reference_reading,
                dict(rig.frame.stack or {}),
                self.cancel,
            )
            self.since = session.now
            self.readings.clear()
            rig.robot.refresh_scan(self.ticket, self.index)
            return
        if label in ("Grip", "Lift"):
            openings = [reading.opening for reading in self.readings]
            if np.ptp(openings) > 1.0:
                raise ValueError(
                    "Jaw opening changed during grasp verification. Holding."
                )
            self.grasp_opening = float(np.median(openings))
            if label == "Grip":
                self.contact = RingContact()
                self.motor_carry = True
                rig.camera.stack_carry = self.layout
                self.lift_origin = tuple(center_of_grip(rig.pose, self.layout)[:2])
                self.diagnostic["liftOrigin"] = self.lift_origin
                where = contact_center(rig.pose, self.layout)
                self.diagnostic["estimatedSlideMm"] = round(
                    float(np.linalg.norm(where - self.layout.pickup)) * 1000, 2
                )
        if label == "Lift" and not miss:
            self.lift = (
                "lifted"
                if not self.motor_carry or self.diagnostic.get("motorContact")
                else "unconfirmed"
            )
            rig.camera.stack_carry = self.layout
        elif label == "Release":
            # Search for the seated ring after opening, never during transport.
            rig.camera.stack_carry = None
            self.motor_carry = False
        elif label == "Withdraw":
            placed = all(reading.seated for reading in self.readings)
            self.diagnostic["placementVerified"] = placed
            self.record(session, label)
            session.stop(
                "Depth confirms the ring around the peg. Motors holding."
                if placed
                else "Jaws opened. Placement unverified. Check the stand. Motors holding."
            )
            return
        continuation = {}
        if self.decision:
            if max(abs(np.subtract(self.reference_reading, rig.pose))) > 0.85:
                raise ValueError("Arm changed during the policy query. Holding.")
            self.guidance, updated, action = self.decision
            self.diagnostic["instantPolicy"] = action
            if updated is not None:
                continuation["continuation"] = updated
        if self.guidance:
            self.diagnostic["demos"] = self.context_ids
        if self.proposed:
            if (
                label != ("Clear post" if miss else "Set opening")
                or max(abs(np.subtract(self.reference_reading, rig.pose))) > 0.85
            ):
                raise ValueError("Arm moved while rechecking the pickup. Holding.")
            self.layout, route = self.proposed
            self.diagnostic["adjustedRing"] = list(self.layout.ring)
            continuation["continuation"] = route
        self.record(session, label)
        rig.robot.refresh_scan(self.ticket, self.index + 1, **continuation)
        if self.decision and continuation:
            self.route = continuation["continuation"]
        if self.proposed:
            self.route = route
            if miss:
                self.tries += 1
                self.lift = self.grasp_opening = self.lift_origin = None
        self.index += 1
        self.reset_check()

    def fresh_registration(self, session):
        """Continue only the current segment while the next CAD mask is processing."""
        rig = session.rig
        sample = getattr(rig.camera, "registration", None)
        frame = rig.frame
        arrived = getattr(getattr(rig.camera, "incoming", None), "arrived", None)
        now = time.perf_counter()
        receiving = isinstance(arrived, float) and 0 <= now - arrived < 0.10
        if (
            not isinstance(sample, Registration)
            or frame is None
            or not frame.calibrated
            or not frame.projection
            or sample.stamp < frame.stamp
            or not 0 <= now - sample.stamp < (0.5 if receiving else 0.25)
            or not 0 <= now - frame.stamp < 0.5
            or frame.generation != self.generation
            or frame.picks is not self.picks
            or not same_view(frame.projection, self.projection)
            or not 0 <= sample.rms <= 5
            or rig.encoder != self.encoder
            or session.workspace != self.workspace
            or sample.generation != self.generation
            or sample.picks is not self.picks
            or not same_view(sample.projection, self.projection)
        ):
            return False
        self.observation_log["registrationUpdates"] = (
            self.observation_log.get("registrationUpdates", 0) + 1
        )
        return True

    def tick(self, session):
        # Keep the last evidence from this step even if the next call to
        # drive() fails before it returns a usable camera frame.
        rig = session.rig
        if self.started is not None and rig and self.index < len(self.route.goals):
            frame = rig.frame
            view = getattr(frame, "stack", None) or {}
            quality = getattr(frame, "quality", None) or {}
            stats = self.observation_log
            elapsed = round((session.now - self.started) * 1000)
            stats.setdefault("startMs", elapsed)
            stats.update(
                stepMs=elapsed - stats["startMs"],
                aligned=bool(frame and frame.calibrated and frame.projection),
                marker=bool(frame and frame.lock_data),
                alignment=getattr(frame, "alignment", ""),
                processingMs=quality.get("processingMs"),
                armLagMs=quality.get("armLagMs"),
                ringFit=view.get("ringFit"),
                postPixels=view.get("postPixels"),
                settled=bool(rig.state.get("scan_settled")),
                job="policy" if self.querying else "correction" if self.job else None,
                confirmations=len(self.readings),
            )
            if frame:
                age = round((time.perf_counter() - frame.stamp) * 1000)
                stats.update(ageMs=age, peakAgeMs=max(age, stats.get("peakAgeMs", 0)))
            else:
                stats["missingTicks"] = stats.get("missingTicks", 0) + 1
                stats["ageMs"] = None
            self.diagnostic.setdefault("step", self.route.goals[self.index][0])
            self.diagnostic["vision"] = stats
        try:
            result = self.drive(session)
        except LateFrame as exc:
            # A late mask must never start, advance or steer a segment.
            rig = session.rig
            state = rig.state
            reply = state.get("enable_request") or {}
            if (
                self.started is None
                or state.get("scan_index") != self.index
                or reply.get("id") != self.ticket
                or not reply.get("ok")
            ):
                raise
            label = self.route.goals[self.index][0]
            self.check_clearance(rig.pose, label)
            if not state.get("scan_settled") or not stationary(rig):
                if not self.fresh_registration(session):
                    raise
                self.readings.clear()
                rig.robot.refresh_scan(self.ticket, self.index)
                return
            if self.late_since is None:
                self.late_since = session.now
            self.diagnostic["cameraWait"] = str(exc)
            self.observation_log["interruption"] = str(exc)
            if session.now - self.late_since >= OCCLUSION_S:
                raise ValueError(f"{label} · {exc} Holding.") from exc
            self.readings.clear()
            self.frame_seen = time.perf_counter()
            self.reason = str(exc)
            if self.since is not None:
                self.recover_until = max(
                    self.recover_until, self.late_since + OCCLUSION_S + REACQUIRE_S
                )
            session.message = f"{label} · Waiting for fresh depth at rest"
            rig.robot.refresh_scan(self.ticket, self.index)
            return
        except (TargetHidden, Settling) as exc:
            # The two-second countdown can finish in the middle of a blink.
            # drive() checks owner/watchdog and live camera on every retry.
            if self.started is not None:
                raise
            if self.hidden_since is None:
                self.hidden_since = session.now
            limit = OCCLUSION_S + (REACQUIRE_S if isinstance(exc, Settling) else 0)
            if session.now - self.hidden_since > limit:
                raise ValueError(
                    "Start view did not recover. Check the path again."
                ) from exc
            session.message = "Waiting for a clear start view · Pause or Esc to cancel"
            return
        self.late_since = None
        if self.started is not None and self.since is None:
            self.hidden_since = None
        if result is None:
            return
        frame, state, index, label = result
        rig = session.rig
        if abs(index - self.index) > 1 or index > self.index:
            raise ValueError("Unexpected stack waypoint.")
        correcting = state.get("scan_correcting", False)
        action = " · Correcting position" if correcting else ""
        retry_hover = label == "Clear post" and self.lift == "miss"
        display = "Rechecking miss" if retry_hover else label
        session.message = f"{display}{action} · Pause or Esc to hold"
        target = self.decode(self.route.goals[index][1])
        offset = (tool(rig.pose)[:3, 3] - tool(target)[:3, 3]) * 1000
        self.diagnostic = {
            "step": label,
            "vision": self.observation_log,
            "goal": target,
            "pose": list(rig.pose),
            "shiftMm": round(self.layout.slide * 1000, 2),
            "ring": list(self.layout.ring),
            "surfaceMm": self.layout.surface_mm,
            "peg": list(self.layout.peg),
            "errorMm": np.round(offset, 2).tolist(),
            "correctionTicks": state.get("scan_trim"),
            "correcting": correcting,
            "gripLoad": state["loads"]["gripper"],
            "gripCommand": state.get("scan_jaw_goal"),
            "settleMs": round(self.settle_time * 1000),
            "pickupCorrectionMm": np.round(
                np.subtract(self.layout.ring, self.reviewed.ring) * 1000, 2
            ).tolist(),
        }
        contact = None
        if index == self.index and (label == "Lift" or label in CARRY):
            if self.motor_carry:
                contact = bool(self.contact.update(state))
                self.diagnostic["motorContact"] = contact
                self.diagnostic["contactSamples"] = len(self.contact.samples)
                if self.contact.samples:
                    self.diagnostic["jawResistanceTicks"] = self.contact.samples[-1][2]
                if label in CARRY:
                    self.lift = "lifted" if contact else "unconfirmed"
            closing_empty = (
                label == "Lift"
                and self.grasp_opening is not None
                and 0 <= rig.pose[5] < self.grasp_opening - 1
                and abs(state["loads"]["gripper"]) < 100
            )
            if self.grasp_opening is None or (
                not closing_empty and not abs(rig.pose[5] - self.grasp_opening) <= 1.0
            ):
                raise ValueError(
                    "Gripper opening changed after pickup. Check for a slip. Holding."
                )
            self.diagnostic["gripOpening"] = self.grasp_opening
        if label in CARRY and self.motor_carry:
            self.diagnostic["estimatedRing"] = center_of_grip(
                rig.pose, self.layout
            ).tolist()
        if index == self.index and self.settling(
            session, label, rig.pose, target, state["scan_settled"], frame
        ):
            return
        if index == self.index and state["scan_settled"]:
            if self.since is None:
                self.since = session.now
                self.frame_seen = frame.stamp
                self.reason = "Waiting for fresh depth. Holding."
            if self.job:
                if session.now - self.since > 6:
                    raise ValueError("Pickup recheck timed out. Holding.")
                session.message = (
                    f"Instant Policy · {label} · {len(self.samples)} demos"
                    if self.querying
                    else "Checking retry path · Pause or Esc to hold"
                    if retry_hover
                    else "Checking corrected pickup · Pause or Esc to hold"
                )
                if self.job.done():
                    self.observation_log["jobMs"] = round(
                        (session.now - self.since) * 1000
                    )
                    if self.querying:
                        self.decision = self.job.result()
                        self.querying = False
                    else:
                        self.proposed = self.job.result()
                    self.job = None
                    self.since = session.now
                    self.frame_seen = frame.stamp
                    self.recover_until = 0
                    self.hidden_since = None
                rig.robot.refresh_scan(self.ticket, self.index)
                return
            if session.now > max(self.since + 3, self.recover_until):
                raise ValueError(f"{label} · {self.reason}")
            if frame.stamp > self.frame_seen:
                self.frame_seen = frame.stamp
                try:
                    if not frame.lock_data:
                        raise TargetHidden("Waiting for fresh marker depth. Holding.")
                    if not stationary(rig):
                        raise ValueError("Waiting for the arm to settle. Holding.")
                    stamp, pose, _ = min(
                        rig.history, key=lambda row: abs(row[0] - frame.stamp)
                    )
                    lag = abs(stamp - frame.stamp)
                    gap = float(np.linalg.norm(tool(pose)[:3, 3] - tool(target)[:3, 3]))
                    self.diagnostic.update(
                        lagMs=round(lag * 1000), gapMm=round(gap * 1000, 2)
                    )
                    if lag > 0.075:
                        raise ValueError(
                            f"Camera and joints {lag * 1000:.0f} ms apart. Holding."
                        )
                    if gap > 0.008:
                        raise ValueError(
                            f"Tip {gap * 1000:.1f} mm off target after correction. Holding."
                        )
                    ring = None
                    if not self.motor_carry and (label == "Lift" or retry_hover):
                        ring = self.missed_ring(
                            frame, pose, state["loads"]["gripper"], high=retry_hover
                        )
                        if label == "Lift" and closing_empty and ring is None:
                            raise TargetHidden(
                                "Possible slip. Looking for the ring on the table."
                            )
                    if ring is None:
                        verify_waypoint(
                            label,
                            frame,
                            pose,
                            self.layout,
                            lifted=self.lift == "lifted",
                            contact=contact,
                        )
                    if label in HOVER:
                        ring = tuple(frame.stack["ring"])
                    if (
                        label in HOVER
                        and not np.linalg.norm(
                            np.subtract(
                                ring,
                                self.reviewed.ring
                                if self.tries == 1
                                else self.layout.ring,
                            )
                        )
                        <= PICKUP_LIMIT
                    ):
                        raise ValueError("Ring left the checked pickup area. Holding.")
                    if (
                        label in CARRY
                        and not retry_hover
                        and contact is None
                        and clear_through_grip(frame, pose, self.layout)
                    ):
                        self.empty_views += 1
                        raise TargetHidden("Possible dropped ring. Check the jaws.")
                    self.empty_views = 0
                    reading = Check(
                        frame.stamp,
                        pose[5],
                        ring,
                        label == "Withdraw" and on_stand(frame, pose, self.layout),
                    )
                except TargetHidden as exc:
                    # Freeze at this waypoint. A late occlusion must leave
                    # time for three NEW confirmations after it clears.
                    if self.hidden_since is None:
                        self.hidden_since = session.now
                        self.recover_until = (
                            min(self.since + 3, session.now) + OCCLUSION_S + REACQUIRE_S
                        )
                    self.reason = str(exc)
                    self.readings.clear()
                except ValueError as exc:
                    self.hidden_since = None
                    self.recover_until = 0.0
                    self.reason = str(exc)
                    self.readings.clear()
                else:
                    self.hidden_since = None
                    if self.readings and (
                        frame.stamp - self.readings[0].stamp > 0.45
                        or (self.readings[-1].ring is None) != (reading.ring is None)
                    ):
                        self.readings.clear()
                    self.readings.append(reading)
            if self.empty_views >= 2:
                raise ValueError(
                    "Possible dropped ring. Camera sees through the grasp. Holding."
                )
            if len(self.readings) >= 3:
                self.advance(session, label)
                return
            elif self.hidden_since is not None:
                session.message = (
                    f"{display} · Holding for a clear view · Pause or Esc to cancel"
                )
            else:
                session.message = f"{display} · Verifying {len(self.readings)}/3 · Pause or Esc to hold"
        rig.robot.refresh_scan(self.ticket, self.index)


async def wait_for_post_plan_frame(rig, cancel, *, timeout=1.5):
    """Planning can leave the latest processed depth frame behind the camera."""
    compiled = time.perf_counter()
    while not cancel.is_set():
        frame = rig.frame
        now = time.perf_counter()
        if now - compiled >= timeout:
            raise ValueError(
                "No fresh depth after planning. Check the camera and marker."
            )
        if frame and compiled < frame.stamp <= now and now - frame.stamp <= 0.25:
            return
        await asyncio.sleep(0.015)
    raise ValueError("Session changed. Check the path again.")


async def wait_for_layout(session, cancel, transfer=None, *, count=6):
    """Collect distinct stable checks. Blinks restart the streak, never the clock."""
    start = time.monotonic()
    last = -1
    seen = 0
    hidden = None
    initial = transfer is None
    heights = []
    while not cancel.is_set() and time.monotonic() - start < 2 + OCCLUSION_S:
        try:
            frame = sensor_check(session.rig)
        except LateFrame:
            # This is a preview. Wait for new measurements, never use the old ones.
            seen = 0
            heights.clear()
            if hidden is None:
                hidden = time.monotonic()
            if time.monotonic() - hidden >= OCCLUSION_S:
                raise
            await asyncio.sleep(0.015)
            continue
        if frame.stamp > last:
            last = frame.stamp
            try:
                if transfer is None:
                    transfer = StackTransfer(session)
                else:
                    transfer.check_start(session)
            except (TargetHidden, Settling, LateFrame) as exc:
                seen = 0
                heights.clear()
                if hidden is None:
                    hidden = time.monotonic()
                limit = OCCLUSION_S + (REACQUIRE_S if isinstance(exc, Settling) else 0)
                if time.monotonic() - hidden > limit:
                    raise ValueError(
                        "View did not recover. Check the ring, peg and marker."
                    ) from exc
            else:
                hidden = None
                heights.append(surface_height(frame.stack))
                seen += 1
                if seen >= count:
                    if initial:
                        # Freeze the observed surface for the whole run, including
                        # a retry. Never move deeper on a negative depth residual.
                        height = max(0.0, round(float(np.median(heights)), 1))
                        scene = replace(transfer.layout, surface_mm=height)
                        for sample in heights:
                            scene.check_surface(sample)
                        transfer.layout = transfer.reviewed = scene
                    return transfer
        await asyncio.sleep(0.015)
    if cancel.is_set():
        raise ValueError("Session changed. Check the path again.")
    raise ValueError("Need steady camera views. Check the setup again.")


@stack_api.post("/check")
async def check_stack(request: Request, example: bool = False, demos: str = ""):
    s = console(request)
    if (
        s.sim
        or s.phase not in IDLE
        or s.voice_state
        or s.library_run
        or s.releasing
        or s.checking_off
        or s.pad_scan
        or not s.rig
        or not s.rig.online
    ):
        raise HTTPException(
            409, "Connect the arm in Real and finish other sessions first."
        )
    rig = s.rig
    if not example and (not rig.encoder or not rig.encoder.offsets):
        raise HTTPException(409, "Apply the calibrated SO-101 joint model first.")
    s.library_run = cancel = Event()
    revision = s.revision
    try:
        ids = demos.split(",") if demos else []
        if not ids:
            raise ValueError("Select at least one PAUL ring demo for Instant Policy.")
        contexts = await run_in_threadpool(s.ring_demos.load, ids)
        if example:
            from .ring_inference import predict

            preview = await run_in_threadpool(predict, s.policy, contexts, cancel)
            transfer = None
        else:
            transfer = await wait_for_layout(s, cancel)
            layout, start = transfer.layout, transfer.start.pose
            if s.revision != revision:
                raise ValueError("Session changed. Check the path again.")
            from .ring_inference import forecast

            guidance, predictions = await run_in_threadpool(
                forecast, s.policy, contexts, layout, cancel
            )
            route, preview = await run_in_threadpool(
                plan_stack,
                layout,
                start,
                rig.encoder,
                rig.grip_bounds,
                guidance=guidance,
            )
            preview.update(forecasts=predictions)
            transfer.guidance = guidance
            transfer.needs_policy = True
            transfer.samples = contexts
            transfer.context_ids = ids
            # Require a frame captured after the CPU-intensive sweep. Then
            # recheck the original arm pose, picks and calibration as usual.
            await wait_for_post_plan_frame(rig, cancel)
            transfer.route = route
            await wait_for_layout(s, cancel, transfer, count=1)
        if (
            cancel.is_set()
            or s.revision != revision
            or s.phase not in IDLE
            or s.voice_state
            or await request.is_disconnected()
        ):
            raise ValueError("Session changed. Check the path again.")
        if transfer:
            # Publish atomically. A raw prediction or failed preview in another
            # tab must not wipe an approved route. Invalidate older buttons on
            # every console only once the new preview is actually ready.
            s.revision += 1
            revision = transfer.revision = s.revision
            s.notice = ""
            preview["transferId"] = transfer.ticket
            s.transfer = transfer
        preview.update(demoIds=ids, cadMesh=surfaces() is not None)
        return JSONResponse(
            {**preview, "example": example, "revision": revision}, headers=PRIVATE
        )
    except (ValueError, RuntimeError, OSError) as exc:
        raise HTTPException(409, str(exc)) from None
    finally:
        cancel.set()
        s.library_run = None
