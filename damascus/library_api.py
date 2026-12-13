"""Local library operations. Reading a saved skill never connects a device."""

import asyncio
from concurrent.futures import CancelledError
from threading import Event

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from .grasp_check import live_opening
from .recovery import completed, forecast
from .rollout import geometry, teaching
from .session import IDLE
from .transfer import START_FRAMES, Transfer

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
