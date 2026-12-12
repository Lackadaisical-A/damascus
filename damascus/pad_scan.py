"""A console-owned calibration pass. Only the serial worker ever sends goals."""

import json
import time
import uuid
from collections import Counter
from dataclasses import asdict

import numpy as np

from robot_control.pose_scan import POSES, targets

from .pad_detector import project
from .policy import BASE, tool
from .scan_tip import measure_tip, surfaces
from .scan_fit import MIN_MATCHES, path_check, solve, start_issue

IDLE_SCAN = {"state": "idle"}


def idle_scan(rig):
    if not rig or not rig.online or not isinstance(rig.pose, (list, tuple, np.ndarray)):
        return IDLE_SCAN
    return {"state": "idle", "startIssue": start_issue(rig.pose[:5])}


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


def same_view(first, second):
    return (
        np.linalg.norm(np.subtract(first["eye"], second["eye"])) <= 0.006
        and np.linalg.norm(np.subtract(first["rays"], second["rays"])) <= 0.018
    )


def search_offset(matches):
    """Observed minus measured-pose FK, in base metres. Never a motor target."""
    offsets = []
    for pose, point in matches:
        if len(pose) != 6 or len(point) != 5 or not 0 <= pose[5] <= 4.5:
            continue
        if not np.isfinite(pose).all() or not np.isfinite(point).all():
            continue
        delta = np.asarray(point[2:]) - tool(pose)[:3, 3]
        if np.linalg.norm(delta) <= 0.085:
            offsets.append(delta)
    if not offsets:
        return None
    # A single confirmed stop is enough to recenter. Later stops must
    # agree with a majority before an isolated outlier can move the guide.
    offsets = np.array(offsets)
    center = np.median(offsets, axis=0)
    inliers = offsets[np.linalg.norm(offsets - center, axis=1) < 0.030]
    if len(inliers) <= len(offsets) / 2:
        return None
    return np.median(inliers, axis=0), len(inliers)


def previous_guide(workspace, projection):
    """Reuse only confirmed, closed-jaw measurements from the same setup."""
    reports = [
        BASE / ".runtime" / name
        for name in ("pad-scan.local.json", "pad-scan-partial.local.json")
    ]
    try:
        recent = sorted(
            (p for p in reports if p.is_file()),
            key=lambda p: p.stat().st_mtime_ns,
            reverse=True,
        )
    except OSError:
        return None
    for path in recent:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["before"] != asdict(workspace):
                return None
            # A fresh marker solve can shift the fitted axes slightly. Compare
            # range and projection at all stops before reusing an old hint.
            prior = record["projection"]
            stops = np.array([tool(q)[:3, 3] for _, q in POSES])
            old_px, old_z = project(prior, stops)
            pixels, depth = project(projection, stops)
            if (
                np.linalg.norm(np.subtract(prior["eye"], projection["eye"])) > 0.01
                or np.linalg.norm(pixels - old_px, axis=1).max() > 8
                or abs(depth - old_z).max() > 0.008
            ):
                return None
            checks = record["results"]["checks"]
            confirmed = [c for c in checks if c["reason"] == "Confirmed"]
            pairs = record["measurements"]
            if len(pairs) != len(confirmed) or len(pairs) > len(POSES):
                continue
            valid = [
                match
                for check, match in zip(confirmed, pairs, strict=True)
                if check["hits"] >= 3
            ]
            hint = search_offset(valid)
            if hint is not None:
                return hint
        except (
            KeyError,
            OSError,
            ValueError,
            TypeError,
            IndexError,
            OverflowError,
            np.linalg.LinAlgError,
        ):
            continue
    return None


def comparison(match, projection, offset=None):
    pose, point = match
    model = tool(pose)[:3, 3]
    projected, _ = project(projection, model)
    difference = (np.asarray(point[2:]) - model) * 1000
    result = dict(
        point=point[:2],
        projected=projected.round(1).tolist(),
        deltaMm=difference.round(1).tolist(),
        gapMm=round(float(np.linalg.norm(difference)), 1),
        gapPx=round(float(np.linalg.norm(projected - point[:2])), 1),
    )
    if offset is not None:
        result["residualMm"] = round(
            float(np.linalg.norm(difference - 1000 * offset)), 1
        )
        result["estimated"] = project(projection, model + offset)[0].round(1).tolist()
    return result


class PadScan:
    def __init__(self, rig, workspace, owner):
        frame = sensor_check(rig)
        if not owner or not frame.lock_data:
            raise ValueError("Show all four corners of the table marker and recheck.")
        if not stationary(rig):
            raise ValueError(
                "The arm is moving. Keep it still for half a second and recheck."
            )
        if (
            rig.state["enabled"]
            or rig.state["claw_enabled"]
            or rig.state.get("scan_index") is not None
        ):
            raise ValueError("Stop following before calibration.")
        surfaces()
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
            "checks": [],
            "probe": {"message": "Matching the jaws with the 3D model…"},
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
        self.reasons = Counter()
        self.completed = 0
        self.offset = None
        self.planned = np.array([tool(q)[:3, 3] for _, q in POSES])
        self.guide(previous_guide(workspace, self.projection), 0)

    def guide(self, hint, first):
        if hint is None:
            return
        delta, count = hint
        # Keep past observations and the verified motor route untouched.
        # Reproject in 3D so perspective changes across the table are respected.
        if first < len(POSES):
            future, _ = project(self.projection, self.planned[first:] + delta)
            if np.any(future < 16) or np.any(future > [1264, 704]):
                return
            self.data["path"][first:] = future.round(1).tolist()
        self.offset = delta
        self.data["guide"] = dict(
            deltaMm=(delta * 1000).round(1).tolist(),
            distanceMm=round(float(np.linalg.norm(delta)) * 1000, 1),
            count=count,
            previous=first == 0,
        )

    def preview(self, session):
        """Test the actual RGB-D pipeline at rest without arming or counting a pose."""
        if self.data["state"] != "ready":
            return
        rig = session.rig
        if (
            session.now - self.entered > 120
            or not rig.online
            or np.max(abs(np.subtract(self.start, rig.pose[:5]))) >= 1.5
        ):
            session.pad_scan = None
            session.notice = "Path expired or arm moved. Check path again."
            session.revision += 1
            return
        probe = self.data["probe"]
        if "done" in probe:
            return
        try:
            frame = self.check(rig, session.workspace)
            match = self.sample(session, frame)
        except (ValueError, RuntimeError, OSError) as exc:
            probe.update(done=True, message=str(exc))
            return
        if match is not None:
            probe.update(
                done=True,
                **comparison(match, self.projection, self.offset),
                message="Stationary check only. The scan measures with the jaws closed.",
            )
        elif session.now - self.entered > 2.1:
            probe.update(done=True, message=self.summary()["reason"])

    def reset_samples(self):
        self.job = None
        self.capture_time = None
        self.readings = []
        self.reasons.clear()
        self.completed = 0
        self.last_frame = -1.0

    def summary(self):
        hits = len(self.readings)
        reason = (
            "Pad positions disagree" if hits >= 3 else "Too few synchronized frames"
        )
        if hits < 3 and self.reasons:
            reason = self.reasons.most_common(1)[0][0]
        return dict(frames=self.completed, hits=hits, reason=reason)

    def check(self, rig, workspace):
        frame = sensor_check(rig)
        p = frame.projection
        if (
            self.workspace != workspace
            or frame.generation != self.generation
            or not same_view(p, self.projection)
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
        self.reset_samples()
        self.data.pop("probe", None)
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
            rig.robot.begin_scan(self.ticket, self.start, close_jaws=True)
            self.powered = True
            self.started = now
            self.data["state"] = "closing"
            session.message = "Closing the empty gripper. Stay clear."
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
        if state.get("scan_closing"):
            return
        if not 0 <= rig.pose[5] <= 4.5:
            raise ValueError("Gripper is still open. Check the empty jaws.")
        if state["scan_index"] != self.index or not state["scan_settled"]:
            self.reset_samples()
            self.data["state"] = "moving"
            session.message = "Moving to " + POSES[self.index][0] + ". Stay clear."
            return
        if self.capture_time is None:
            self.capture_time = now
            self.data["state"] = "sampling"
            session.message = (
                "Measuring the closed tip at " + POSES[self.index][0] + "."
            )
        match = self.sample(session, frame)
        if match is not None or now - self.capture_time >= 2.1:
            self.finish_pose(session, match)

    def sample(self, session, frame):
        rig = session.rig
        if self.job is not None and self.job.done():
            point, reason = self.job.result()
            self.job = None
            self.completed += 1
            if point is not None:
                self.readings.append((self.sample_pose, point))
            else:
                self.reasons[reason] += 1
        match = self.consensus()
        if match is not None:
            return match
        if self.job is not None or frame.stamp - self.last_frame < 0.07:
            return
        self.last_frame = frame.stamp
        if not rig.history or not stationary(rig):
            self.reasons["Arm still settling"] += 1
            return
        if not frame.lock_data:
            self.reasons["Table marker hidden"] += 1
            return
        stamp, pose, _ = min(rig.history, key=lambda h: abs(frame.stamp - h[0]))
        if abs(stamp - frame.stamp) > 0.05:
            self.reasons["Camera and arm more than 50 ms apart"] += 1
            return
        self.sample_pose = tuple(pose)
        if self.powered and not 0 <= pose[5] <= 4.5:
            self.reasons["Waiting for closed jaws"] += 1
            return
        self.job = session.pool.submit(
            measure_tip, frame, self.sample_pose, self.offset
        )

    def consensus(self):
        if len(self.readings) < 3:
            return None
        poses, points = map(np.asarray, zip(*self.readings))
        center = np.median(points, axis=0)
        good = (np.linalg.norm(points[:, :2] - center[:2], axis=1) < 4) & (
            np.linalg.norm(points[:, 2:] - center[2:], axis=1) < 0.010
        )
        if (
            good.sum() < max(3, 0.7 * len(points))
            or np.ptp(poses[good, :5], axis=0).max() > 0.8
        ):
            return None
        return np.median(poses[good], axis=0).tolist(), np.median(
            points[good], axis=0
        ).tolist()

    def finish_pose(self, session, match):
        check = self.summary()
        if match:
            check["reason"] = "Confirmed"
            check.update(comparison(match, self.projection, self.offset))
        self.data["checks"].append(check)
        self.reset_samples()
        self.data["observations"].append(match[1][:2] if match else None)
        if match:
            self.matches.append(match)
            self.data["accepted"] = len(self.matches)
            self.guide(search_offset(self.matches), self.index + 1)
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
            causes = Counter(
                c["reason"] for c in self.data["checks"] if c["reason"] != "Confirmed"
            )
            why = (
                (" " + causes.most_common(1)[0][0] + ".")
                if causes and len(self.matches) < MIN_MATCHES
                else ""
            )
            message = f"{exc}{why} The arm is holding. Calibration unchanged."
        session.set("stopped", message, "")
        self.save_report(session)

    def save_report(self, session, failure=None):
        # Keep only numeric observations and the original calibration. No RGB.
        name = "pad-scan-partial.local.json" if failure else "pad-scan.local.json"
        path = BASE / ".runtime" / name
        try:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(
                json.dumps(
                    {
                        "before": asdict(self.workspace),
                        "projection": self.projection,
                        "measurements": self.matches,
                        "interruption": failure,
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
