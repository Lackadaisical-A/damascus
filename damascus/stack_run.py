"""Supervised, one-shot PAUL Stack run. The client never supplies a target pose."""

import asyncio
import time
from dataclasses import dataclass
from threading import Event

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from .feedback import unproject, without_jaws
from .library_api import PRIVATE, console
from .pad_detector import project
from .pad_scan import sensor_check, stationary
from .policy import tool
from .session import IDLE
from .stack_plan import (
    StackLayout,
    aligned,
    center_of_grip,
    check_obstacles,
    plan_stack,
    rim_distances,
)
from .stack_vision import RING_HEIGHT, TOP, stand_axis
from .transfer import Transfer

stack_api = APIRouter(prefix="/api/stack")


@dataclass(frozen=True)
class Start:
    pose: list
    cloud: None = None


def read_layout(frame, floor):
    data = frame.stack
    if not data or data["issues"] or not frame.stable or not frame.lock_data:
        raise ValueError("Wait for the ring, peg and marker to settle on the guides.")
    scene = StackLayout(tuple(data["ring"]), tuple(data["peg"]), floor)
    scene.check()
    return scene


def carried(frame, pose, layout):
    """Count dark lifted wall pixels away from the jaws, desk and shaft."""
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
    if wall.sum() < 24:
        return False
    # A speck or a single dark stripe near one finger is insufficient.
    theta = np.arctan2(delta[wall, 0], delta[wall, 1])
    return len(np.unique(np.floor((theta + np.pi) * 6 / np.pi) % 12)) >= 3


def verify_waypoint(label, frame, pose, layout):
    """Reject an unverified pickup or carry. No prediction can certify contact."""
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
    center = center_of_grip(pose, layout)
    if label in (
        "Approach",
        "Set opening",
        "Lift",
        "Clear post",
        "Over peg",
        "Above tip",
        "Thread",
    ) and (peg is None or np.linalg.norm(np.subtract(peg, layout.peg)) > 0.003):
        raise ValueError("Peg moved or hidden. Holding.")
    if label in ("Approach", "Set opening") and (
        "ring" not in view
        or np.linalg.norm(np.subtract(view["ring"], layout.ring)) > 0.003
    ):
        raise ValueError("Ring moved or hidden before descent. Holding.")
    if label in ("Straddle", "Align", "Grip"):
        if abs(center[2] - layout.ring[2]) > 0.0025:
            raise ValueError("The measured rim height is off. Holding.")
        inside, outside = rim_distances(pose, np.asarray(layout.ring))
        if (
            min(inside, outside) < -1.25
            or (label == "Straddle" and min(inside, outside) < 1)
            or (label != "Straddle" and abs(inside) > 1.5)
            or (label == "Grip" and abs(outside) > 1.8)
        ):
            raise ValueError("The measured pads missed the rim. Holding.")
    if label in ("Lift", "Clear post", "Over peg", "Above tip", "Thread"):
        if (
            "ring" in view
            and np.linalg.norm(np.subtract(view["ring"], layout.ring)) < 0.008
        ):
            raise ValueError("The ring is still at pickup. Holding.")
        if not carried(frame, pose, layout):
            raise ValueError("Cannot verify the ring between the jaws. Holding.")
    if label in ("Above tip", "Thread"):
        distance = np.linalg.norm(center[:2] - peg[:2])
        if distance > 0.003 or abs(tool(pose)[2, 2]) < 0.998:
            raise ValueError("Bore is not centered over the peg. Holding.")
    if label == "Thread" and abs(center[2] - layout.floor - TOP + 0.002) > 0.002:
        raise ValueError("Check the measured height over the taper. Holding.")


class StackTransfer(Transfer):
    """Share the physical worker, held-button protocol and torque controls."""

    needs_policy = False

    def __init__(self, session):
        self.layout = read_layout(sensor_check(session.rig), session.workspace.z)
        super().__init__(session, Start(list(session.rig.pose)))

    def check_start(self, session):
        frame = self.check_view(session)
        rig = session.rig
        current = read_layout(frame, self.workspace.z)
        if (
            not stationary(rig)
            or max(abs(np.subtract(self.start.pose, rig.pose))) > 0.85
            or np.linalg.norm(np.subtract(current.ring, self.layout.ring)) > 0.0025
            or np.linalg.norm(np.subtract(current.peg, self.layout.peg)) > 0.0025
        ):
            raise ValueError("Arm, ring or stand moved. Check the path again.")
        self.check_rest(rig)
        check_obstacles(rig.pose, self.layout)
        return current

    def tick(self, session):
        result = self.drive(session)
        if result is None:
            return
        frame, state, index, label = result
        rig = session.rig
        if abs(index - self.index) > 1 or index > self.index:
            raise ValueError("Unexpected stack waypoint.")
        session.message = (
            f"{index + 1}/{len(self.route.goals)} · {label} · Release to hold"
        )
        check_obstacles(rig.pose, self.layout, low=True)
        if index == self.index and state["scan_settled"]:
            if self.since is None:
                self.since = session.now
                self.frame_seen = frame.stamp
                self.reason = "Waiting for fresh depth. Holding."
            if session.now - self.since > 3:
                raise ValueError(self.reason)
            if frame.stamp > self.frame_seen and frame.lock_data and stationary(rig):
                self.frame_seen = frame.stamp
                stamp, pose, _ = min(
                    rig.history, key=lambda row: abs(row[0] - frame.stamp)
                )
                target = self.decode(self.route.goals[index][1])
                try:
                    if (
                        abs(stamp - frame.stamp) > 0.075
                        or np.linalg.norm(tool(pose)[:3, 3] - tool(target)[:3, 3])
                        > 0.008
                    ):
                        raise ValueError("The arm missed its waypoint. Holding.")
                    verify_waypoint(label, frame, pose, self.layout)
                    self.readings.append(frame.stamp)
                except ValueError as exc:
                    self.reason = str(exc)
                    self.readings.clear()
            if len(self.readings) >= 3:
                if label == "Lift":
                    self.lift = "lifted"
                self.record(session, label)
                if label == "Withdraw":
                    session.stop(
                        "Jaws opened above the peg. Check the ring on the stand. Motors holding."
                    )
                    return
                self.index += 1
                self.reset_check()
            else:
                session.message = (
                    f"{label} · Verifying {len(self.readings)}/3 · Release to hold"
                )
        elif index == self.index and self.since is not None:
            raise ValueError("Arm moved during stack verification. Holding.")
        rig.robot.refresh_scan(self.ticket, self.index)


@stack_api.post("/check")
async def check_stack(request: Request, example: bool = False):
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
    if not rig.encoder or not rig.encoder.offsets:
        raise HTTPException(409, "Apply the calibrated SO-101 joint model first.")
    s.transfer = None
    s.library_run = cancel = Event()
    revision = s.revision
    try:
        if example:
            frame = rig.frame
            rise = ((frame.stack if frame else None) or {}).get("riseMm", 0) / 1000
            layout = StackLayout.example(s.workspace.z, rise if rise >= 0.020 else 0)
            start = aligned(layout, layout.ring, layout.floor + 0.158, 38)
            transfer = None
        else:
            transfer = StackTransfer(s)
            layout, start = transfer.layout, transfer.start.pose
            # Require independent steady camera readings before compiling.
            last = -1
            seen = 0
            while seen < 6:
                if (
                    cancel.is_set()
                    or s.revision != revision
                    or time.monotonic() - transfer.created > 2
                ):
                    raise ValueError("Need six steady frames. Check the setup again.")
                if rig.frame and rig.frame.stamp > last:
                    transfer.check_start(s)
                    last = rig.frame.stamp
                    seen += 1
                await asyncio.sleep(0.025)
        route, preview = await run_in_threadpool(
            plan_stack, layout, start, rig.encoder, rig.grip_bounds
        )
        if (
            cancel.is_set()
            or s.revision != revision
            or s.phase not in IDLE
            or s.voice_state
            or await request.is_disconnected()
        ):
            raise ValueError("Session changed. Check the path again.")
        if transfer:
            transfer.route = route
            transfer.check_start(s)
            preview["transferId"] = transfer.ticket
            s.transfer = transfer
        return JSONResponse(
            {**preview, "example": example, "revision": revision}, headers=PRIVATE
        )
    except (ValueError, RuntimeError, OSError) as exc:
        raise HTTPException(409, str(exc)) from None
    finally:
        cancel.set()
        s.library_run = None
