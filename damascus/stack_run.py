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


class TargetHidden(ValueError):
    """The camera is live, but part of the required scene is not visible."""


class Settling(ValueError):
    """Both targets returned. Wait for the camera's independent stable flag."""


# Only the observation clock gets this allowance. The held-button, motor,
# sensor freshness and whole-run clocks continue in real time.
OCCLUSION_S = 1.0
REACQUIRE_S = 0.5  # 350 ms steady view at start, or three fresh images at rest.


def read_layout(frame, floor):
    data = frame.stack
    if not data or not frame.lock_data:
        raise TargetHidden("Waiting for the marker and live targets.")
    if data.get("ambiguousPeg") or data.get("ambiguousRing"):
        raise ValueError("Multiple targets in view. Check the path again.")
    if data.get("liftedRing") is not None:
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
    ):
        if view.get("ambiguousPeg"):
            raise ValueError("Several possible pegs. Holding.")
        if peg is None:
            raise TargetHidden("Cannot see the peg. Holding.")
        if np.linalg.norm(np.subtract(peg, layout.peg)) > 0.003:
            raise ValueError("Peg moved. Holding.")
    if label in ("Approach", "Set opening"):
        if view.get("ambiguousRing") or view.get("liftedRing") is not None:
            raise ValueError("Pickup changed. Check the ring on its support.")
        if "ring" not in view:
            raise TargetHidden("Cannot confirm the ring opening and rim. Holding.")
        if view.get("supportPct", 100) < 64:
            raise TargetHidden("Cannot confirm the surface around the ring. Holding.")
        drift = np.linalg.norm(np.subtract(view["ring"], layout.ring))
        if drift > 0.003:
            raise ValueError(
                f"Ring center is {drift * 1000:.1f} mm from the checked pickup. "
                "Holding. Check the path again."
            )
    if label in ("Center", "Straddle", "Grip"):
        expected_z = layout.ring[2] + (0.021 if label == "Center" else 0)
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
        where = layout.grasped if label == "Grip" else np.asarray(layout.ring)
        inside, outside = rim_distances(pose, where)
        if (
            min(inside, outside) < -1.25
            or (label == "Straddle" and min(inside, outside) < 1)
            or (label == "Grip" and abs(inside) > 1.5)
            or (label == "Grip" and abs(outside) > 1.8)
        ):
            raise ValueError("The measured pads missed the rim. Holding.")
    if label in ("Lift", "Clear post", "Over peg", "Above tip", "Thread"):
        if (
            "ring" in view
            and min(
                np.linalg.norm(np.subtract(view["ring"], p))
                for p in (layout.ring, layout.grasped)
            )
            < 0.008
        ):
            raise ValueError("The ring is still at pickup. Holding.")
        if not carried(frame, pose, layout):
            raise TargetHidden("Cannot verify the ring between the jaws. Holding.")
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
        if (
            not stationary(rig)
            or max(abs(np.subtract(self.start.pose, rig.pose))) > 0.85
        ):
            raise ValueError("Arm moved. Check the path again.")
        self.check_rest(rig)
        check_obstacles(rig.pose, self.layout)
        # A visible change is still a change if the other part is hidden.
        view = frame.stack or {}
        for name, expected in (("ring", self.layout.ring), ("peg", self.layout.peg)):
            if (
                view.get(name) is not None
                and np.linalg.norm(np.subtract(view[name], expected)) > 0.0025
            ):
                raise ValueError(f"{name.title()} moved. Check the path again.")
        return read_layout(frame, self.workspace.z)

    def reset_check(self):
        super().reset_check()
        self.hidden_since = None
        self.recover_until = 0.0

    def tick(self, session):
        try:
            result = self.drive(session)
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
            session.message = "Waiting for a clear start view · Release to cancel"
            return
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
        session.message = (
            f"{index + 1}/{len(self.route.goals)} · {label}{action} · Release to hold"
        )
        target = self.decode(self.route.goals[index][1])
        offset = (tool(rig.pose)[:3, 3] - tool(target)[:3, 3]) * 1000
        self.diagnostic = {
            "step": label,
            "goal": target,
            "pose": list(rig.pose),
            "shiftMm": round(self.layout.slide * 1000, 2),
            "ring": list(self.layout.ring),
            "peg": list(self.layout.peg),
            "errorMm": np.round(offset, 2).tolist(),
            "correctionTicks": state.get("scan_trim"),
            "correcting": correcting,
        }
        check_obstacles(rig.pose, self.layout, low=True)
        if index == self.index and state["scan_settled"]:
            if self.since is None:
                self.since = session.now
                self.frame_seen = frame.stamp
                self.reason = "Waiting for fresh depth. Holding."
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
                    verify_waypoint(label, frame, pose, self.layout)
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
                    self.readings.append(frame.stamp)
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
            elif self.hidden_since is not None:
                session.message = (
                    f"{label} · Holding for a clear view · Release to cancel"
                )
            else:
                session.message = (
                    f"{label} · Verifying {len(self.readings)}/3 · Release to hold"
                )
        elif index == self.index and self.since is not None:
            raise ValueError("Arm moved during stack verification. Holding.")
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
    while not cancel.is_set() and time.monotonic() - start < 2 + OCCLUSION_S:
        frame = sensor_check(session.rig)
        if frame.stamp > last:
            last = frame.stamp
            try:
                if transfer is None:
                    transfer = StackTransfer(session)
                else:
                    transfer.check_start(session)
            except (TargetHidden, Settling) as exc:
                seen = 0
                if hidden is None:
                    hidden = time.monotonic()
                limit = OCCLUSION_S + (REACQUIRE_S if isinstance(exc, Settling) else 0)
                if time.monotonic() - hidden > limit:
                    raise ValueError(
                        "View did not recover. Check the ring, peg and marker."
                    ) from exc
            else:
                hidden = None
                seen += 1
                if seen >= count:
                    return transfer
        await asyncio.sleep(0.015)
    if cancel.is_set():
        raise ValueError("Session changed. Check the path again.")
    raise ValueError("Need steady camera views. Check the setup again.")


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
            transfer = await wait_for_layout(s, cancel)
            layout, start = transfer.layout, transfer.start.pose
            if s.revision != revision:
                raise ValueError("Session changed. Check the path again.")
        route, preview = await run_in_threadpool(
            plan_stack, layout, start, rig.encoder, rig.grip_bounds
        )
        if transfer:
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
