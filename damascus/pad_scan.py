"""A console-owned calibration pass. Only the serial worker ever sends goals."""

import json
import time
import uuid
from collections import Counter
from dataclasses import asdict, replace

import numpy as np

from robot_control.pose_scan import HOLDOUT, scan_poses, targets

from .camera import base_projection
from .pad_detector import project
from .plane import wide_table
from .policy import BASE, tool
from .scan_fit import (
    MIN_MATCHES,
    PRIOR_PICKUP,
    path_check,
    solve,
    solve_pickup,
    start_issue,
)
from .scan_tip import measure_tip, surfaces
from .workspace import Workspace

IDLE_SCAN = {"state": "idle"}
PREVIOUS_REPORT = "pad-scan-previous.local.json"


class ViewMismatch(ValueError):
    """A saved scan disagrees with the current camera geometry."""


def idle_scan(rig):
    if not rig or not rig.online or not isinstance(rig.pose, (list, tuple, np.ndarray)):
        return IDLE_SCAN
    return {
        "state": "idle",
        "startIssue": start_issue((getattr(rig, "command_pose", None) or rig.pose)[:5]),
    }


class LateFrame(ValueError):
    """No usable synchronized view. A settled robot can wait without advancing."""


def sensor_check(rig):
    if not rig.online:
        raise ValueError("Connect the SO-101 and wait for live measurements.")
    frame = rig.frame
    if rig.camera.fixed is not None:
        raise ValueError(
            "Replace the marker and unlock the camera before checking the route."
        )
    if frame is None:
        detail = getattr(rig.camera, "error", "")
        raise LateFrame(
            f"No current RGB-D frame. {detail or 'Waiting for a synchronized pair.'}"
        )
    if frame.color.shape != (720, 1280, 3):
        raise ValueError("The live RGB image must be 1280 × 720.")
    if not frame.calibrated or not frame.projection:
        raise LateFrame(
            "Camera alignment unavailable. " + getattr(frame, "alignment", "")
        )
    age = time.perf_counter() - frame.stamp
    if age > 0.25:
        raise LateFrame(
            f"Need fresh camera data. Last aligned frame is {age * 1000:.0f} ms old."
        )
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


def pickup_projection(frame, workspace):
    """Preview the wide fit on a live depth frame without saving it."""
    transform, depth, k, floor = frame.lock_data
    if abs(floor - workspace.z) > 1e-6:
        raise ValueError("Wait for the current table height.")
    candidate, stats = wide_table(transform, depth, k, workspace)
    projection = base_projection(candidate, k, depth.shape[1], depth.shape[0])
    if workspace.pickup_fit:
        # The active camera already applied the wide fit at registration.
        # Validate it here, without applying a second rotation.
        if not same_view(projection, frame.projection):
            raise ValueError("Table depth changed. Recheck the camera and marker.")
        return frame.projection, stats
    return projection, stats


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


def prior_pickup_route(record):
    if record.get("pickup") is not True:
        return False
    return [tuple(p["angles"]) for p in record["results"]["poses"]] == [
        q for _, q in PRIOR_PICKUP
    ]


def read_matches(record, workspace, projection, encoder, *, review=False):
    """Replay synchronized measurements only in the original camera frame.

    Remeasuring the drop translates BOTH the camera and its observations in
    base Z. The same physical points must still project onto the same pixels.
    """
    old = Workspace(**record["before"])
    if (old.encoder_id, old.model_offsets) != (
        workspace.encoder_id,
        workspace.model_offsets,
    ):
        raise ValueError(
            "This scan predates the current joint model. Use Check path to verify it at rest."
        )
    if replace(old, height=workspace.height) != workspace:
        raise ValueError("Marker or rail settings changed. Use a fresh scan.")
    prior = dict(record["projection"])
    dz = workspace.z - old.z
    prior["eye"] = (np.asarray(prior["eye"]) + [0, 0, dz]).tolist()
    poses = (
        PRIOR_PICKUP
        if prior_pickup_route(record)
        else scan_poses(record.get("pickup") is True)
    )
    stops = np.array([tool(q)[:3, 3] for _, q in poses])
    old_px, old_z = project(prior, stops)
    pixels, depth = project(projection, stops)
    eye_mm = 1000 * np.linalg.norm(np.subtract(prior["eye"], projection["eye"]))
    shift_px = np.linalg.norm(pixels - old_px, axis=1).max()
    depth_mm = 1000 * abs(depth - old_z).max()
    if not np.isfinite([eye_mm, shift_px, depth_mm]).all():
        raise ValueError("Invalid camera projection. Use a fresh scan.")
    if eye_mm > 10 or shift_px > 8 or depth_mm > 8:
        raise ViewMismatch(
            f"Camera view differs by {eye_mm:.1f} mm, up to {shift_px:.1f} px "
            f"and {depth_mm:.1f} mm in depth. Check the marker and camera before rescanning."
        )
    result = record["results"]
    checks = result["checks"]
    confirmed = [c for c in checks if c["reason"] == "Confirmed"]
    pairs = record["measurements"]
    if len(pairs) != len(confirmed) or len(pairs) > len(poses):
        raise ValueError("Incomplete scan measurements.")
    if review and (
        record.get("interruption")
        or len(checks) != len(poses)
        or result.get("accepted") != len(pairs)
        or [tuple(p["angles"]) for p in result["poses"]] != [q for _, q in poses]
    ):
        raise ValueError("Need a complete scan of the current route.")
    key = record.get("encoderId")
    if key and (not encoder or key != encoder.key):
        raise ValueError("The saved arm calibration changed. Use a fresh scan.")
    matches = []
    for check, (pose, point) in zip(confirmed, pairs, strict=True):
        if (
            check["hits"] < 3
            or len(pose) != 6
            or not 0 <= pose[5] <= 4.5
            or len(point) != 5
            or not np.isfinite([*pose, *point]).all()
        ):
            raise ValueError("Need confirmed closed-jaw 3D measurements.")
        if not key and encoder:
            pose = encoder.from_legacy(pose)
        point = [*point[:4], point[4] + dz]
        if np.linalg.norm(project(prior, point[2:])[0] - point[:2]) > 4:
            raise ValueError("Saved depth and pixels disagree.")
        matches.append((pose, point))
    return matches, prior


def review_measurements(path, workspace, projection, encoder, pickup):
    """Choose by camera compatibility only, before fitting any measurements."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record.get("pickup") is True) != pickup:
        raise ValueError("This report uses a different route. Run a fresh pickup scan.")
    try:
        pairs, prior = read_matches(record, workspace, projection, encoder, review=True)
    except ViewMismatch as mismatch:
        previous = path.with_name(PREVIOUS_REPORT)
        if not pickup or not previous.is_file():
            raise
        older = json.loads(previous.read_text(encoding="utf-8"))
        if (
            older.get("pickup") is not True
            or not encoder
            or older.get("encoderId") != encoder.key
            or record.get("encoderId") != encoder.key
        ):
            raise
        try:
            pairs, prior = read_matches(
                older, workspace, projection, encoder, review=True
            )
        except ValueError as exc:
            raise mismatch from exc
        return older, pairs, prior, True
    return record, pairs, prior, False


def previous_guide(workspace, projection, encoder=None, *, pickup=False):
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
            if (record.get("pickup") is True) != pickup:
                continue
            valid, _ = read_matches(record, workspace, projection, encoder)
            if pickup:
                indices = [
                    i
                    for i, check in enumerate(record["results"]["checks"])
                    if check["reason"] == "Confirmed"
                ]
                valid = [
                    pair for i, pair in zip(indices, valid, strict=True) if i != HOLDOUT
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
    def __init__(self, rig, workspace, owner, *, reviewing=False, pickup=False):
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
        self.encoder = getattr(rig, "encoder", None)
        self.pickup = pickup
        self.prior_route = False
        self.poses = scan_poses(pickup)
        self.source_projection = frame.projection
        self.projection = frame.projection
        table = None
        if pickup:
            if (
                not self.encoder
                or not self.encoder.offsets
                or self.encoder.key != workspace.encoder_id
                or self.encoder.offsets != workspace.model_offsets
                or self.encoder.reach_trim != workspace.reach_trim
            ):
                raise ValueError("Pickup scan needs the matching arm calibration.")
            self.projection, table = pickup_projection(frame, workspace)
        self.reviewing = reviewing
        self.start = tuple(rig.pose[:5])
        self.command_start = tuple((getattr(rig, "command_pose", None) or rig.pose)[:5])
        if reviewing:
            path, gap = [], None
        else:
            surfaces()
            targets(
                rig.robot.joint_mapping,
                rig.state["raw_limits"],
                rig.robot.config,
                pickup=pickup,
            )
            path, gap = path_check(
                self.command_start,
                workspace,
                self.projection,
                self.encoder,
                rig.pose[5],
                pickup=pickup,
            )
        self.owner = owner
        self.workspace = workspace
        self.generation = frame.generation
        self.ticket = uuid.uuid4().hex
        self.entered = time.monotonic()
        self.data = {
            "state": "ready",
            "path": path,
            "clearance": gap,
            "poses": [{"name": label, "angles": q} for label, q in self.poses],
            "pickup": pickup,
            "table": table,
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
        self.planned = np.array(
            [
                tool(self.encoder.pose(q) if self.encoder else q)[:3, 3]
                for _, q in self.poses
            ]
        )
        if not reviewing:
            self.guide(
                previous_guide(workspace, self.projection, self.encoder, pickup=pickup),
                0,
            )

    def guide(self, hint, first):
        if hint is None:
            return
        delta, count = hint
        # Keep past observations and the verified motor route untouched.
        # Reproject in 3D so perspective changes across the table are respected.
        if first < len(self.poses):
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
            or not same_view(p, self.source_projection)
        ):
            raise ValueError(
                "Camera or marker reference changed. Check the route again."
            )
        return replace(frame, projection=self.projection) if self.pickup else frame

    def check_start(self, rig, workspace):
        frame = self.check(rig, workspace)
        if (
            not stationary(rig)
            or np.max(np.abs(np.subtract(self.start, rig.pose[:5]))) >= 1.5
        ):
            raise ValueError("Start pose changed. Recheck the route.")
        if not frame.lock_data:
            raise ValueError("Show the paper or phone marker before starting.")
        if self.pickup:
            current, _ = pickup_projection(rig.frame, workspace)
            if self.encoder != rig.encoder or not same_view(current, self.projection):
                raise ValueError(
                    "Table plane or arm calibration changed. Check the route again."
                )

    def arm(self, rig, workspace, owner, clear):
        now = time.monotonic()
        if (
            self.reviewing
            or owner != self.owner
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
            rig.robot.begin_scan(
                self.ticket, self.command_start, close_jaws=True, pickup=self.pickup
            )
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
            session.message = "Moving to " + self.poses[self.index][0] + ". Stay clear."
            return
        if self.capture_time is None:
            self.capture_time = now
            self.data["state"] = "sampling"
            session.message = (
                "Measuring the closed tip at " + self.poses[self.index][0] + "."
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
        # Once the joint fit is applied, the old camera offset belongs to
        # a different frame. Start the depth-guided tip search on the new
        # projection. This is a search center only, never a measured offset.
        hint = self.offset
        if hint is None and self.encoder and self.encoder.offsets:
            hint = np.zeros(3)
        self.job = session.pool.submit(measure_tip, frame, self.sample_pose, hint)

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
            if not self.pickup or self.index != HOLDOUT:
                guide = self.matches
                if self.pickup and self.index > HOLDOUT:
                    guide = [
                        m
                        for i, m in zip(self.confirmed(), self.matches, strict=True)
                        if i != HOLDOUT
                    ]
                self.guide(search_offset(guide), self.index + 1)
        remaining = len(self.poses) - 1 - self.index
        if remaining and len(self.matches) + remaining >= MIN_MATCHES:
            self.index += 1
            self.data.update(index=self.index, state="moving")
            return
        # End motion before any fit or disk access. Stay powered at the last
        # measured pose and never initiate a return sweep on failure.
        session.hold()
        self.begin_fit(session, self.projection)

    def refit(self, session):
        """Validate a completed local scan without issuing a drive permit."""
        if not self.reviewing or not self.encoder:
            raise ValueError("Wait for encoder measurements.")
        path = BASE / ".runtime" / "pad-scan.local.json"
        if not path.is_file():
            raise ValueError("No saved scan yet. Check the path for a new scan.")
        try:
            record, self.matches, prior, previous = review_measurements(
                path, self.workspace, self.projection, self.encoder, self.pickup
            )
            self.prior_route = prior_pickup_route(record)
            if self.prior_route:
                self.data["poses"] = [
                    {"name": name, "angles": q} for name, q in PRIOR_PICKUP
                ]
            self.data.update(
                reused=True, previousReport=previous, accepted=len(self.matches)
            )
            hits = iter(self.matches)
            for item in record["results"]["checks"]:
                check = {k: item[k] for k in ("frames", "hits", "reason")}
                if check["reason"] == "Confirmed":
                    check.update(comparison(next(hits), prior))
                self.data["checks"].append(check)
                self.data["observations"].append(check.get("point"))
        except (
            KeyError,
            TypeError,
            IndexError,
            json.JSONDecodeError,
            np.linalg.LinAlgError,
            OverflowError,
        ) as exc:
            raise ValueError("Unreadable saved scan. Take a new scan.") from exc
        self.begin_fit(session, prior)

    def confirmed(self):
        return [
            i for i, c in enumerate(self.data["checks"]) if c["reason"] == "Confirmed"
        ]

    def begin_fit(self, session, projection):
        self.data["state"] = "fitting"
        session.set("idle", "Checking each pose against the others…", "")
        args = self.matches, self.workspace, projection, self.encoder
        if self.pickup:
            self.job = session.pool.submit(
                solve_pickup, *args, self.confirmed(), self.prior_route
            )
        else:
            self.job = session.pool.submit(solve, *args)
        self.finish_fit(session)

    def finish_fit(self, session):
        if not self.job.done():
            return
        self.entered = session.now
        try:
            proposal, report = self.job.result()
            if self.pickup:
                # A visual correction cannot turn a previously checked
                # segment into a route that violates the saved margins.
                _, report["routeMarginMm"] = path_check(
                    self.poses[-1][1],
                    proposal,
                    self.projection,
                    replace(
                        self.encoder,
                        offsets=proposal.model_offsets,
                        reach_trim=proposal.reach_trim,
                    ),
                    1,
                    pickup=True,
                )
            self.proposal = proposal
            self.data.update(state="review", report=report)
            message = (
                "Saved measurements verified. Review the proposed alignment."
                if self.reviewing
                else "Scan complete. Review the proposed alignment. The arm is holding."
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            self.data["state"] = "rejected"
            causes = Counter(
                c["reason"] for c in self.data["checks"] if c["reason"] != "Confirmed"
            )
            why = (
                (" " + causes.most_common(1)[0][0] + ".")
                if causes and len(self.matches) < MIN_MATCHES
                else ""
            )
            status = "No motion requested." if self.reviewing else "The arm is holding."
            message = f"{exc}{why} {status} Calibration unchanged."
        session.set("stopped", message, "")
        if not self.reviewing:
            self.save_report(session)

    def save_report(self, session, failure=None):
        # Keep only numeric observations and the original calibration. No RGB.
        name = "pad-scan-partial.local.json" if failure else "pad-scan.local.json"
        path = BASE / ".runtime" / name
        try:
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "before": asdict(self.workspace),
                        "pickup": self.pickup,
                        "encoderId": self.encoder.key if self.encoder else None,
                        "projection": self.projection,
                        "measurements": self.matches,
                        "interruption": failure,
                        "results": self.data,
                    },
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            if self.pickup and not failure and path.is_file():
                previous = path.with_name(PREVIOUS_REPORT)
                backup = previous.with_suffix(".tmp")
                backup.write_bytes(path.read_bytes())
                backup.replace(previous)
            tmp.replace(path)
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
        if self.encoder and self.encoder != session.rig.encoder:
            raise ValueError("Encoder calibration changed. Recheck the scan.")
        if not frame.lock_data or session.rig.state.get("scan_index") is not None:
            raise ValueError("Wait for a visible marker and a stopped arm.")
        if self.pickup:
            current, _ = pickup_projection(session.rig.frame, self.workspace)
            if not same_view(current, self.projection):
                raise ValueError(
                    "Table plane changed during the scan. Repeat with a clear table."
                )
        session.calibrate_table(**asdict(self.proposal))
