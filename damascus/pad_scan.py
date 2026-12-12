"""A console-owned calibration pass. Only the serial worker ever sends goals."""

import json
import time
import uuid
from dataclasses import asdict

import numpy as np

from robot_control.pose_scan import POSES, targets

from .pad_detector import detect_pad, network
from .policy import BASE
from .scan_fit import MIN_MATCHES, path_check, solve

IDLE_SCAN = {"state": "idle"}


def sensor_check(rig):
    if not rig.online:
        raise ValueError("Connect the SO-101 and wait for live measurements.")
    frame = rig.frame
    if rig.camera.fixed is not None:
        raise ValueError(
            "Replace the marker and unlock the camera before checking the route."
        )
    if (
        frame is None
        or not frame.calibrated
        or not frame.projection
        or time.perf_counter() - frame.stamp > 0.25
        or frame.color.shape != (720, 1280, 3)
    ):
        raise ValueError("Need fresh 1280 × 720 RGB, depth and table alignment.")
    if frame.rms is None or frame.rms > 5:
        raise ValueError("Unstable table depth. Verify marker size and placement.")
    return frame


def stationary(rig):
    recent = [
        pose[:5] for stamp, pose, _ in rig.history if time.perf_counter() - stamp < 0.45
    ]
    return len(recent) >= 5 and np.max(np.ptp(recent, axis=0)) < 0.8


class PadScan:
    def __init__(self, rig, workspace, owner):
        frame = sensor_check(rig)
        if not owner or not frame.lock_data or not stationary(rig):
            raise ValueError(
                "Keep the marker visible and arm still, then check the route again."
            )
        if (
            rig.state["enabled"]
            or rig.state["claw_enabled"]
            or rig.state.get("scan_index") is not None
        ):
            raise ValueError("Stop following before calibration.")
        network()
        targets(rig.robot.joint_mapping, rig.state["raw_limits"], rig.robot.config)
        self.start = tuple(rig.pose[:5])
        path, gap = path_check(self.start, workspace, frame.projection)
        self.owner = owner
        self.workspace = workspace
        self.generation = frame.generation
        self.projection = frame.projection
        self.ticket = uuid.uuid4().hex
        self.entered = time.monotonic()
        self.data = {
            "state": "ready",
            "path": path,
            "clearance": gap,
            "poses": [{"name": label, "angles": q} for label, q in POSES],
            "index": 0,
            "accepted": 0,
            "observations": [],
            "start": self.start,
        }
        self.index = 0
        self.matches = []
        self.readings = []
        self.capture_time = None
        self.job = None
        self.last_frame = -1.0
        self.proposal = None
        self.powered = False

    def check(self, rig, workspace):
        frame = sensor_check(rig)
        p = frame.projection
        if (
            self.workspace != workspace
            or frame.generation != self.generation
            or np.linalg.norm(np.subtract(p["eye"], self.projection["eye"])) > 0.006
            or np.linalg.norm(np.subtract(p["rays"], self.projection["rays"])) > 0.018
        ):
            raise ValueError(
                "Camera or marker reference changed. Check the route again."
            )
        return frame

    def check_start(self, rig, workspace):
        frame = self.check(rig, workspace)
        if (
            not stationary(rig)
            or np.max(np.abs(np.subtract(self.start, rig.pose[:5]))) >= 1.5
        ):
            raise ValueError("Start pose changed. Recheck the route.")
        if not frame.lock_data:
            raise ValueError("Show the paper or phone marker before starting.")

    def arm(self, rig, workspace, owner, clear):
        now = time.monotonic()
        if (
            owner != self.owner
            or clear is not True
            or self.data["state"] != "ready"
            or now - self.entered > 120
        ):
            raise ValueError(
                "Check the route and confirm a clear workspace in this tab."
            )
        self.check_start(rig, workspace)
        self.entered = self.watch = now
        self.data["state"] = "countdown"

    def tick(self, session):
        now = session.now
        rig = session.rig
        frame = self.check(rig, session.workspace)
        if now - self.watch > 0.75 or now - self.entered > 115:
            raise ValueError(
                "Calibration stopped. Console watchdog or time limit expired."
            )
        if not self.powered:
            session.remaining = max(0.0, 5 - (now - self.entered))
            if session.remaining > 0:
                return
            self.check_start(rig, session.workspace)
            rig.robot.begin_scan(self.ticket, self.start)
            self.powered = True
            self.started = now
            self.data["state"] = "moving"
            session.message = "Starting from the measured arm position."
            return

        state = rig.state
        reply = state.get("enable_request")
        if not reply or reply["id"] != self.ticket:
            if now - self.started > 1:
                raise ValueError("No acknowledgment from the motor controller.")
            return
        if not reply["ok"]:
            raise ValueError(reply["detail"])
        if state["scan_index"] is None:
            raise ValueError(state["message"])
        rig.robot.refresh_scan(self.ticket, self.index)
        if state["scan_index"] != self.index or not state["scan_settled"]:
            self.readings = []
            self.capture_time = None
            self.job = None
            self.data["state"] = "moving"
            session.message = "Moving to " + POSES[self.index][0] + ". Stay clear."
            return
        if self.capture_time is None:
            self.capture_time = now
            self.data["state"] = "sampling"
            session.message = "Checking the fixed pad at " + POSES[self.index][0] + "."
        if self.job is not None and self.job.done():
            point = self.job.result()
            self.job = None
            if point is not None:
                self.readings.append((self.sample_pose, point))
        match = self.consensus()
        if match is not None or now - self.capture_time >= 1.45:
            self.finish_pose(session, match)
            return
        if (
            self.job is not None
            or frame.stamp - self.last_frame < 0.07
            or not rig.history
        ):
            return
        stamp, pose, _ = min(rig.history, key=lambda h: abs(frame.stamp - h[0]))
        if (
            abs(stamp - frame.stamp) > 0.05
            or not stationary(rig)
            or not frame.lock_data
        ):
            return
        self.last_frame = frame.stamp
        self.sample_pose = tuple(pose)
        self.job = session.pool.submit(detect_pad, frame, self.sample_pose)

    def consensus(self):
        if len(self.readings) < 3:
            return None
        poses, points = map(np.asarray, zip(*self.readings))
        center = np.median(points, axis=0)
        good = np.linalg.norm(points - center, axis=1) < 4
        if (
            good.sum() < max(3, 0.7 * len(points))
            or np.ptp(poses[good, :5], axis=0).max() > 0.8
        ):
            return None
        return np.median(poses[good], axis=0).tolist(), np.median(
            points[good], axis=0
        ).tolist()

    def finish_pose(self, session, match):
        self.job = None
        self.capture_time = None
        self.readings = []
        self.data["observations"].append(match[1] if match else None)
        if match:
            self.matches.append(match)
            self.data["accepted"] = len(self.matches)
        remaining = len(POSES) - 1 - self.index
        if remaining and len(self.matches) + remaining >= MIN_MATCHES:
            self.index += 1
            self.data.update(index=self.index, state="moving")
            return
        # End motion before any fit or disk access. Stay powered at the last
        # measured pose and never initiate a return sweep on failure.
        session.hold()
        self.data["state"] = "review"
        self.entered = session.now
        try:
            self.proposal, report = solve(self.matches, self.workspace, self.projection)
            self.data["report"] = report
            message = (
                "Scan complete. Review the proposed alignment. The arm is holding."
            )
        except ValueError as exc:
            self.data["state"] = "rejected"
            message = f"{exc} The arm is holding. Calibration unchanged."
        session.set("stopped", message, "")
        # Keep only numeric observations and the original calibration. No RGB.
        path = BASE / ".runtime" / "pad-scan.local.json"
        try:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(
                json.dumps(
                    {
                        "before": asdict(self.workspace),
                        "projection": self.projection,
                        "measurements": self.matches,
                        "results": self.data,
                    },
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
        except OSError:
            session.notice = "Could not save the local scan report."

    def apply(self, session, owner):
        if (
            not self.proposal
            or self.data["state"] != "review"
            or self.owner != owner
            or time.monotonic() - self.entered > 300
        ):
            raise ValueError(
                "No current verified result for this tab. Check the route again."
            )
        frame = self.check(session.rig, session.workspace)
        if not frame.lock_data or session.rig.state.get("scan_index") is not None:
            raise ValueError("Wait for a visible marker and a stopped arm.")
        session.calibrate_table(**asdict(self.proposal))
