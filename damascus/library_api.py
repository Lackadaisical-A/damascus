"""Local library operations. Reading a saved skill never connects a device."""

import asyncio
import time
from concurrent.futures import CancelledError
from dataclasses import replace
from threading import Event

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from .bottle import Bottle, pads
from .conditioning import cycle
from .feedback import (
    MAX_PAD_ERROR,
    PICKUP_ERROR,
    bottle_surface,
    measured_error,
    pickup_error,
    unproject,
)
from .grasp_check import hand_preview, live_opening
from .open_jaws import measure_open
from .pad_scan import pickup_projection, same_view, sensor_check, stationary
from .recovery import completed, forecast
from .rollout import geometry, teaching
from .session import IDLE
from .targets import paired_cloud
from .transfer import START_FRAMES, Transfer, measured_start
from .transfer_plan import jaw_clearance
from .workspace import Workspace

library = APIRouter(prefix="/api/skills")
PRIVATE = {"Cache-Control": "no-store"}


class Rename(BaseModel):
    title: str = Field(max_length=64)


def console(request):
    if request.headers.get("origin") != "http://" + request.headers.get("host", ""):
        raise HTTPException(403, "Use the local console.")
    return request.app.state.session


def read(operation, *args):
    try:
        return operation(*args)
    except FileNotFoundError:
        raise HTTPException(404, "This recording is unavailable.") from None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise HTTPException(422, "Could not read the saved skill.") from None


@library.get("")
def catalog(request: Request):
    return JSONResponse(read(request.app.state.session.skills.catalog), headers=PRIVATE)


@library.post("/{key}/rename")
def rename(request: Request, key: str, body: Rename):
    store = console(request).skills
    try:
        return JSONResponse(store.rename(key, body.title), headers=PRIVATE)
    except ValueError:
        raise HTTPException(422, "Choose a name between 1 and 64 characters.") from None
    except (OSError, KeyError, TypeError, AttributeError):
        raise HTTPException(409, "Could not rename the saved skill.") from None


@library.get("/{key}/{track}")
def timeline(request: Request, key: str, track: str):
    store = request.app.state.session.skills
    if track == "policy":
        data = read(store.prediction, key)
    elif track == "taught":
        meta, samples = read(store.load, key)
        data = teaching(samples, meta["source"] == "simulation")
    else:
        raise HTTPException(404)
    return JSONResponse(data, headers=PRIVATE)


@library.post("/{key}/recover")
async def recover(request: Request, key: str):
    s = console(request)
    if s.phase not in IDLE or s.voice_state or s.releasing or s.library_run is not None:
        raise HTTPException(409, "Finish the current session first.")
    try:
        copy = await run_in_threadpool(s.skills.recover, key)
        return JSONResponse(read(s.skills.describe, copy), headers=PRIVATE)
    except FileNotFoundError:
        raise HTTPException(404, "This recording is unavailable.") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    except (OSError, KeyError, TypeError, AttributeError):
        raise HTTPException(
            409, "Could not recover this demo. The original is unchanged."
        ) from None


async def settle_bottle(request, session, transfer, cancel):
    views = [transfer.start]
    deadline = asyncio.get_running_loop().time() + 1.5
    while len(views) < START_FRAMES:
        # Windows' asyncio clock can have a 15.625 ms resolution. Shorter
        # sleeps on a busy loop spin and starve the camera and serial threads.
        await asyncio.sleep(0.045)
        if cancel.is_set():
            raise HTTPException(409, "Prediction canceled.")
        if session.phase not in IDLE or session.revision != transfer.revision:
            raise ValueError("Session changed. Recheck the real path.")
        if asyncio.get_running_loop().time() > deadline:
            raise ValueError("Need a steady live depth stream. Recheck the view.")
        frame = session.rig.frame
        if frame is not None and frame.stamp > views[-1].stamp:
            views.append(transfer.check_start(session))
    if await request.is_disconnected():
        raise HTTPException(409, "Prediction canceled.")
    transfer.set_start(views)


def outlined_view(frame, obs, floor):
    """Isolate the operator's stationary outline before fitting a cylinder.

    The general-purpose color tracker can merge a pink lid with a red jaw.
    Use only measured depth and matching pixels inside the operator's polygon.
    This temporary observation never replaces the tracker or policy input.
    """
    pick = frame.picks[0]
    if not pick.polygon:
        return obs
    contour = np.int32(pick.polygon)
    u, v, w, h = cv2.boundingRect(contour)
    roi = np.s_[v : v + h, u : u + w]
    inside = np.zeros((h, w), dtype="uint8")
    cv2.fillPoly(inside, [contour - np.int32([u, v])], 1)
    depth = frame.images.depth[roi]
    y, x = np.nonzero(
        inside & pick.model.mask(frame.color[roi]) & (depth > 0.09) & (depth < 1.7)
    )
    points = unproject(frame.projection, x + u, y + v, depth[y, x])
    points = points[(points[:, 2] > floor + 0.004) & (points[:, 2] < floor + 0.13)]
    if len(points) < 60:
        raise ValueError(
            "Trace the current bottle from base to cap, excluding the jaws."
        )
    return replace(obs, cloud=paired_cloud([points, obs.cloud[1024:]]))


def finger_report(samples, views, frames, floor, workspace=None):
    """A snapshot for the operator. Cannot issue a ticket or modify a plan."""
    events = cycle(samples)
    if events is None:
        raise ValueError("Choose a demonstration with one grasp and release.")
    _, close, release = events
    opening = float(np.median([s.pose[5] for s in samples[close:release]]))
    start = measured_start(views)
    bottle = Bottle.fit(start.cloud[:1024], floor)
    # Confirm the body independently of the cap and the red printed jaws.
    walls = [
        bottle_surface(f, f.images.depth, bottle.center, floor, bottle) for f in frames
    ]
    if (
        sum(
            hit is not None and np.linalg.norm(hit[0].center - bottle.center) < 0.005
            for hit in walls
        )
        < 2
    ):
        raise ValueError("Need a visible bottle wall. Outline the body and cap again.")
    checks = [
        measure_open(f, v.pose, bottle, floor)
        for f, v in zip(frames, views[-3:], strict=True)
    ]
    shift = measured_error([m.delta for m in checks])
    if shift is None:
        raise ValueError(
            next(
                (m.detail for m in checks if m.delta is None),
                "Finger measurements disagree. Keep the jaws stationary.",
            )
        )
    center = pads(start.pose, opening).mean(0) + shift
    gap = (bottle.center - center[:2]) * 1000
    model_gap = jaw_clearance(start.pose, floor)
    desk = float(np.median([m.desk for m in checks if m.delta is not None]))
    extended = bool(workspace and workspace.pickup_fit)
    error = pickup_error(shift, desk)
    shift_norm = error if extended else float(np.linalg.norm(shift))
    at_pickup = (
        0.005 < center[2] - floor < bottle.height - 0.005 and np.linalg.norm(gap) < 25
    )
    result = {
        "forwardMm": round(float(gap[0]), 1),
        "leftMm": round(float(gap[1]), 1),
        "heightMm": round(float(center[2] - floor) * 1000, 1),
        "diameterMm": round(bottle.radius * 2000),
        "matches": sum(m.delta is not None for m in checks),
        "modelGapMm": round(model_gap * 1000, 1),
        "visibleGapMm": round(float(model_gap + shift[2]) * 1000, 1),
        "mismatchMm": round(shift_norm * 1000, 1),
        "limitMm": int(1000 * (PICKUP_ERROR if extended else MAX_PAD_ERROR)),
        "outOfTolerance": shift_norm >= PICKUP_ERROR
        if extended
        else shift_norm > MAX_PAD_ERROR,
        "deskDeltaMm": round(desk * 1000, 1),
        "offsetMm": np.round(shift * 1000, 1).tolist(),
    }
    if workspace:
        try:
            _, result["table"] = pickup_projection(frames[-1], workspace)
        except ValueError as exc:
            result["tableIssue"] = str(exc)
        if extended:
            result["pickupCheck"] = (
                "outside"
                if not at_pickup
                else "passed"
                if error < PICKUP_ERROR
                and model_gap + shift[2] >= 0.010
                and "table" in result
                else "failed"
            )
    return result


@library.post("/{key}/fingers")
async def fingers(request: Request, key: str):
    s = console(request)
    rig, revision = s.rig, s.revision
    if not rig or s.phase not in IDLE or s.library_run or s.voice_state or s.releasing:
        raise HTTPException(409, "Check the open fingers while idle in Real.")
    s.library_run = cancel = Event()
    try:
        meta, samples = await run_in_threadpool(read, s.skills.load, key)
        # This diagnostic uses only the demonstrated aperture. A previous
        # take from the same arm is useful here, never as a new motion plan.
        if meta["source"] == "simulation":
            raise ValueError("Choose a physical demonstration from this calibration.")
        saved = Workspace(**meta["workspace"])
        if saved != s.workspace and not (
            s.workspace.pickup_fit
            and rig.encoder
            and saved.encoder_id == s.workspace.encoder_id == rig.encoder.key
        ):
            raise ValueError("Choose a physical demonstration from this calibration.")
        first = sensor_check(rig)
        views, frames = [], []

        def unchanged():
            if (
                s.revision != revision
                or s.rig is not rig
                or s.phase not in IDLE
                or cancel.is_set()
            ):
                raise ValueError("Scene changed. Check the fingers again.")

        deadline = time.monotonic() + 1.5
        while len(views) < START_FRAMES:
            unchanged()
            if time.monotonic() > deadline or await request.is_disconnected():
                raise ValueError("Need a clear bottle outline and steady joints.")
            f = sensor_check(rig)
            if (
                not all(f.picks)
                or f.picks is not first.picks
                or not rig.encoder
                or not rig.encoder.offsets
                or not same_view(first.projection, f.projection)
            ):
                raise ValueError("Outline the bottle and tray in the calibrated view.")
            obs = rig.observe()
            if (
                obs
                and f.lock_data
                and stationary(rig)
                and (not views or obs.stamp > views[-1].stamp)
            ):
                views.append(outlined_view(f, obs, s.workspace.z))
                if len(views) > START_FRAMES - 3:
                    frames.append(f)
            if len(views) < START_FRAMES:
                await asyncio.sleep(0.045)
        result = await run_in_threadpool(
            finger_report, samples, views, frames, s.workspace.z, s.workspace
        )
        unchanged()
        return JSONResponse(result, headers=PRIVATE)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    finally:
        s.library_run = None


@library.post("/{key}/predict")
async def predict(
    request: Request, key: str, live: bool = False, physical: bool = False
):
    s = console(request)
    if s.phase not in IDLE or s.voice_state or s.releasing or s.library_run is not None:
        raise HTTPException(409, "Finish the current session first.")
    if not s.policy.ready:
        raise HTTPException(409, "Wait for the local model to load.")
    s.transfer = None
    transfer = current = None
    if physical and (s.sim or not live or s.checking_off or s.pad_scan):
        raise HTTPException(
            409, "Check a fresh live scene in Real mode outside calibration."
        )
    if live:
        if not s.rig or not s.rig.online or not s.rig.frame or not s.rig.frame.stable:
            raise HTTPException(409, "Need a connected arm and both objects in view.")
        current = s.rig.observe()
        if current is None:
            raise HTTPException(409, "Need a synchronized arm and camera reading.")
        if physical:
            try:
                transfer = Transfer(s, current)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from None
    floor = s.workspace.z
    s.library_run = cancel = Event()

    def run():
        meta, samples = read(s.skills.load, key)
        simulated = meta["source"] == "simulation"
        if not meta["compatible"]:
            raise HTTPException(
                409, "The saved model version differs. Playback is still available."
            )
        if live and simulated:
            raise HTTPException(409, "Use a real demonstration for a live scene.")
        if not physical and meta["source"] == "hand" and not meta.get("recovery"):
            samples = hand_preview(samples)
        start = current if live else samples[0]
        if transfer:
            start = transfer.policy_start(meta, samples)
        elif live:
            start = live_opening(samples, start)
        if cancel.is_set():
            raise CancelledError()
        height = floor if live else meta["floor"]
        if transfer:
            preview = forecast(
                s.policy, samples, start, height, cancel, build=transfer.plan
            )
            return JSONResponse(preview, headers=PRIVATE)
        if meta.get("recovery"):
            result = forecast(s.policy, samples, start, height, cancel)
        else:
            result = s.policy.infer(
                samples, start, simulated=simulated, floor=height, cancel=cancel
            )
        result.update(geometry(start.cloud, simulated))
        if not cancel.is_set() and not live:
            if (
                meta.get("recovery")
                and meta["hasPolicy"]
                and not completed(result)
                and completed(s.skills.prediction(key))
            ):
                # Show this run honestly, but keep the verified preview on disk.
                result["retained"] = True
            else:
                s.skills.save_policy(key, result)
        return JSONResponse(result, headers=PRIVATE)

    try:
        if transfer:
            await settle_bottle(request, s, transfer, cancel)
        job = asyncio.create_task(run_in_threadpool(run))
        while not job.done():
            await asyncio.wait([job], timeout=0.25)
            if await request.is_disconnected():
                cancel.set()
        if job.cancelled() or cancel.is_set():
            if not job.cancelled():
                job.exception()
            raise HTTPException(409, "Prediction canceled.")
        response = job.result()
        if transfer:
            if s.phase not in IDLE or s.revision != transfer.revision or s.voice_state:
                raise HTTPException(409, "Session changed. Recheck the real path.")
            transfer.check_start(s)
            s.notice = ""
            s.transfer = transfer
        return response
    except (OSError, RuntimeError, ValueError) as exc:
        if transfer and isinstance(exc, ValueError):
            raise HTTPException(409, str(exc)) from None
        raise HTTPException(
            409, "Prediction failed. The teaching example is still saved."
        ) from None
    finally:
        cancel.set()
        s.library_run = None
