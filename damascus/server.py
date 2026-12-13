"""Loopback-only HTTP/WebSocket bridge for the local PAUL console."""

import argparse
import asyncio
import logging
import os
import socket
import time
from contextlib import asynccontextmanager, suppress

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse

from .camera import marker_svg
from .library_api import library
from .live import stream_frames
from .policy import BASE, Policy
from .rig import Rig
from .rollout import teaching
from .session import MOTION, Session
from .skills import Skills
from .stack_run import stack_api
from .voice import Speaker

logger = logging.getLogger(__name__)


def app_for(simulate=False):
    @asynccontextmanager
    async def lifespan(app):
        (BASE / ".runtime").mkdir(exist_ok=True)
        policy = Policy()
        rig = None if simulate else Rig()
        session = Session(
            rig, policy, Speaker(), Skills(BASE / "recordings" / "skills")
        )
        app.state.session = session
        policy.start()
        if rig:
            rig.start()

        async def update():
            while True:
                try:
                    session.tick(time.monotonic())
                except Exception as exc:
                    logger.exception("Session held")
                    session.stop(str(exc), True)
                    await asyncio.sleep(0.2)
                await asyncio.sleep(0.016)

        task = asyncio.create_task(update())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            session.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    app.include_router(library)
    app.include_router(stack_api)

    @app.middleware("http")
    async def local_only(request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/api/status")
    async def status():
        s = app.state.session
        frame = s.rig.frame if s.rig else None
        return {
            "app": "damascus",
            "transferControl": "bottle-feedback-v1",
            "mode": "simulation" if s.sim else "hardware",
            "phase": s.phase,
            "scanMessage": s.message if s.pad_scan or s.phase in ("transfer", "error", "stopped") else "",
            "scan": s.pad_scan.data if s.pad_scan else None,
            "method": "hand" if s.hand else "paul",
            "rangesSaved": bool(s.rig and s.rig.ranges_saved),
            "calibration": s.capture_stage,
            "policy": s.policy.ready,
            "camera": bool(s.rig and s.rig.frame),
            "registered": bool(s.rig and s.rig.frame and s.rig.frame.calibrated),
            "alignment": frame.alignment if frame else "",
            "locked": bool(s.rig and getattr(s.rig.camera, "fixed", None) is not None),
            "planeRms": frame.rms if frame else None,
            "labels": frame.labels if frame else [],
            "targetIssues": frame.issues if frame else {},
            "stableTargets": bool(frame and frame.stable),
            "tracking": frame.tracking if frame else "",
            "trackingQuality": getattr(frame, "quality", None),
            "stack": getattr(frame, "stack", None),
            "bottle": getattr(frame, "bottle", None),
            "can": getattr(frame, "can", None),
            "covered": len(s.covered),
            "bridged": s.bridged,
            "manualTargets": bool(frame and any(frame.picks)),
            "reach": frame.reach if frame else None,
            "height": s.workspace.height,
            "modelFit": bool(
                s.rig
                and s.rig.online
                and getattr(s.rig, "encoder", None)
                and s.rig.encoder.offsets
            ),
            "travel": s.workspace.travel,
            "marker_mm": s.workspace.marker_mm,
            "markerSource": s.workspace.source,
            "screen_mm": s.workspace.screen_mm,
            "yaw": s.workspace.yaw,
            "arm": bool(s.rig and s.rig.online),
            "servos": {
                key: s.rig.state.get(key)
                for key in (
                    "torque",
                    "loads",
                    "loop_hz",
                    "alignment_deg_s",
                    "claw_lead_fraction",
                    "wrist_event",
                    "grip_contact",
                    "grip_relief",
                    "grip_check",
                    "hand_grip",
                    "grasp",
                    "tuning",
                    "controls",
                    "claw_input",
                )
            }
            if s.rig and s.rig.online
            else None,
            "wearable": bool(s.rig and s.rig.fresh),
        }

    @app.get("/api/preview/{preview_id}/{track}")
    async def preview(preview_id: str, track: str):
        # Large timelines are immutable per ID. Keep them off the control channel.
        s = app.state.session
        if s.preview_id != preview_id or s.phase not in ("processing", "preview"):
            raise HTTPException(404)
        samples, simulated, prediction = list(s.samples), s.sim, s.prediction
        if track != "taught" and (track != "policy" or prediction is None):
            raise HTTPException(404)

        def encode():
            data = teaching(samples, simulated) if track == "taught" else prediction
            return JSONResponse(data, headers={"Cache-Control": "no-store"})

        return await run_in_threadpool(encode)

    @app.get("/api/marker.svg")
    async def marker():
        return Response(marker_svg(), media_type="image/svg+xml")

    @app.get("/phone-scan.png")
    async def phone_scan():
        return FileResponse(BASE / "output/phone/PAUL-scan.png", media_type="image/png")

    @app.get("/phone-marker.png")
    async def phone_marker():
        return FileResponse(
            BASE / "output/phone/PAUL-marker.png", media_type="image/png"
        )

    @app.get("/table-marker.pdf")
    async def placement_sheet():
        return FileResponse(
            BASE / "output/pdf/PAUL-table-marker.pdf", media_type="application/pdf"
        )

    @app.get("/api/view/{mode}")
    async def view(mode: str):
        rig = app.state.session.rig
        if not rig or mode not in ("rgb", "depth", "mask"):
            raise HTTPException(404)

        return StreamingResponse(
            stream_frames(rig.camera, mode, lambda: app.state.session.rig is rig),
            media_type="multipart/x-mixed-replace; boundary=paul",
            headers={
                "Cache-Control": "no-store",
                "Cross-Origin-Resource-Policy": "same-origin",
            },
        )

    @app.websocket("/ws")
    async def control(sock: WebSocket):
        if sock.headers.get("origin") != "http://" + sock.headers.get("host", ""):
            await sock.close(code=1008)
            return
        await sock.accept()
        s = app.state.session
        owner = object()

        async def publish():
            while True:
                await sock.send_json(s.view(include_preview=False, owner=owner))
                await asyncio.sleep(0.075)

        sender = asyncio.create_task(publish())
        try:
            while True:
                msg = await sock.receive_json()
                if not isinstance(msg, dict):
                    continue
                action = msg.get("action")
                if action == "heartbeat":
                    s.last_heartbeat = time.monotonic()
                elif action in ("transfer_watch", "transfer_end"):
                    s.command(action, owner=owner, token=msg.get("token"))
                elif action == "scan_watch":
                    if (
                        s.phase == "pad_scan"
                        and s.pad_scan
                        and s.pad_scan.owner is owner
                    ):
                        s.pad_scan.watch = time.monotonic()
                elif action == "stop":
                    s.command("stop")
                elif action == "stop_off":
                    # A stale tab can always cancel motion, never drop a load.
                    s.command(
                        "stop_off" if msg.get("revision") == s.revision else "stop"
                    )
                elif msg.get("revision") == s.revision and action in (
                    "transfer_begin",
                    "ring_button",
                    "ring_slot",
                    "scan_connect",
                    "scan_table",
                    "scan_plan",
                    "scan_refit",
                    "scan_begin",
                    "scan_apply",
                    "mode",
                    "method",
                    "hand_begin",
                    "hand_grip",
                    "workspace",
                    "reference",
                    "voice",
                    "confirm",
                    "prepare",
                    "remount",
                    "ranges",
                    "zero_lift",
                    "finish",
                    "preview",
                    "save_again",
                    "live",
                    "sound",
                    "pick",
                ):
                    s.command(
                        action,
                        owner=owner,
                        **{
                            k: v
                            for k, v in msg.items()
                            if k
                            in (
                                "text",
                                "clear",
                                "token",
                                "closeJaws",
                                "target",
                                "supported",
                                "outline",
                                "yaw",
                                "x",
                                "y",
                                "height",
                                "forward",
                                "right",
                                "travel",
                                "marker_mm",
                                "screen_mm",
                                "source",
                            )
                        },
                    )
        except (WebSocketDisconnect, ValueError):
            pass
        finally:
            sender.cancel()
            if s.phase == "transfer" and s.transfer and s.transfer.owner is owner:
                s.stop("Transfer console disconnected. Check the arm.")
            elif s.phase == "pad_scan" and s.pad_scan and s.pad_scan.owner is owner:
                s.stop("Calibration console disconnected. Check the arm.")
            elif (s.phase in MOTION - {"pad_scan", "transfer"}) or s.voice_state:
                s.stop("Console disconnected. Start setup again.")

    app.mount("/", StaticFiles(directory=BASE / "frontend/dist", html=True))
    return app


if __name__ == "__main__":
    load_dotenv(BASE / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--paired", action="store_true")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    if args.quiet:
        os.environ["PAUL_SPEECH"] = "0"
    config = uvicorn.Config(
        app_for(args.simulate),
        host="127.0.0.1",
        port=args.port,
        ws_max_size=4096,
        access_log=False,
        # Don't let a stale multipart camera stream block session.close().
        timeout_graceful_shutdown=4,
        ws="websockets-sansio",
    )
    if args.paired:
        # Retain both local bookmarks with one session, camera owner and GPU process.
        with socket.socket() as first, socket.socket() as second:
            first.bind(("127.0.0.1", 8765))
            second.bind(("127.0.0.1", 8767))
            uvicorn.Server(config).run(sockets=[first, second])
    else:
        uvicorn.Server(config).run()
