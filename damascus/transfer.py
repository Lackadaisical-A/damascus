"""Supervised real-time SO-101 transfers. Serial commands stay on the worker."""

import json
import time
import uuid
from dataclasses import replace
from threading import Event

import numpy as np

from robot_control.joints import JOINTS
from robot_control.transfer import check_range

from .bottle import Bottle, check_contacts, pads
from .feedback import PICKUP_ERROR, BottleCarry, consistent_error, inspect, pickup_error
from .open_jaws import measure_open
from .pad_scan import same_view, sensor_check, stationary
from .policy import BASE, tool
from .targets import paired_cloud
from .transfer_plan import (
    centers,
    clearance,
    compile_route,
    decode,
    jaw_clearance,
    revise,
)
from .workspace import Workspace

LOOK = {"Set opening", "Align", "Lift", "Clear rim", "Carry", "Over tray"}
START_FRAMES = 9


def measured_start(views):
    """Pool visible wall samples only at a stationary start, before inference."""
    stamps = np.array([v.stamp for v in views])
    if (
        len(views) != START_FRAMES
        or np.any(np.diff(stamps) <= 0)
        or stamps[-1] - stamps[0] > 1.5
        or any(v.estimated or not v.opened for v in views)
        or np.max(np.ptp([v.pose for v in views], axis=0)) > 0.85
    ):
        raise ValueError("Need nine fresh, steady views with open jaws.")
    positions = np.stack([centers(v.cloud) for v in views])
    if np.any(
        np.linalg.norm(positions - np.median(positions, axis=0), axis=2)
        > [0.005, 0.009]
    ):
        raise ValueError("Bottle or tray moved during the depth check.")
    # Only the narrow arc on the bottle needs temporal coverage. Preserve
    # the latest synchronized tray pixels for subsequent depth comparisons.
    last = views[-1]
    wall = np.concatenate([v.cloud[:1024] for v in views])
    return replace(last, cloud=paired_cloud([wall, last.cloud[1024:]]))


def save_report(path, events, reason):
    path.parent.mkdir(exist_ok=True)
    data = json.dumps({"events": events, "outcome": reason}, allow_nan=False)
    # Preserve the previous attempt when the next run finishes. These are
    # local numeric traces only. No frames, credentials or audio are stored.
    archive = path.parent / "transfers"
    archive.mkdir(exist_ok=True)
    archive.joinpath(f"{time.time_ns()}.local.json").write_text(data, encoding="utf-8")
    path.write_text(data, encoding="utf-8")


class Transfer:
    """One expiring plan built off-thread, authorized once by the visible tab."""

    run_once = False

    def __init__(self, session, start):
        rig = session.rig
        frame = sensor_check(rig)
        if getattr(frame, "can", None) is not None:
            raise ValueError("Use hand teaching and 3D preview for cans. Real transfer requires a bottle.")
        if "rimVisible" in (getattr(frame, "bottle", None) or {}):
            raise ValueError("A rim grasp supports teaching and 3D preview only.")
        if not rig.encoder or not rig.encoder.offsets:
            raise ValueError("Apply a fitted arm model before checking a real path.")
        self.ticket = uuid.uuid4().hex
        self.owner = self.started = self.route = None
        self.index = 0
        self.revision = session.revision
        self.encoder = rig.encoder
        self.workspace = session.workspace
        self.grip_bounds = rig.grip_bounds
        self.picks = frame.picks
        self.generation = frame.generation
        self.projection = frame.projection
        self.centers = centers(start.cloud) if start.cloud is not None else None
        self.start = start
        self.created = time.monotonic()
        self.cancel = Event()
        self.events = []
        self.tries = 1
        self.queries = 0
        self.lift = None
        self.bottle_carry = None
        self.grip_origin = None
        self.reach_bias = None
        self.realigned = False
        self.samples = None
        self.reset_check()
        self.check_start(session)

    def reset_check(self):
        self.since = self.job = self.proposed = self.reference_reading = None
        self.frame_seen = -1
        self.readings = []
        self.optics = []
        self.optical_stamp = None
        self.diagnostic = {}
        self.reason = "Waiting for a synchronized bottle view."

    def finish(self, session, reason):
        self.cancel.set()
        if self.bottle_carry is not None and session.rig:
            session.rig.camera.bottle_carry = None
            self.bottle_carry = None
        for future in self.optics:
            future.cancel()
        if self.job:
            self.job.cancel()
        if self.started is not None and self.diagnostic:
            self.events.append({**self.diagnostic, "outcome": reason})
        if self.started is not None and self.events:
            # A session may close before its writer runs. Resolve its own
            # destination now, while its recording directory is still active.
            path = BASE / ".runtime/last-transfer.local.json"
            session.pool.submit(save_report, path, list(self.events), reason)

    needs_policy = True

    def check_view(self, session):
        rig = session.rig
        if not rig or not rig.online or (self.needs_policy and not session.policy.ready):
            raise ValueError("Lost connection to the arm or policy.")
        frame = sensor_check(rig)
        if (
            rig.encoder != self.encoder
            or session.workspace != self.workspace
            or frame.generation != self.generation
            or frame.picks is not self.picks
            or not same_view(frame.projection, self.projection)
        ):
            raise ValueError(
                "Camera, selections or calibration changed. Recheck the path."
            )
        return frame

    def check_start(self, session):
        rig = session.rig
        frame = self.check_view(session)
        if not (frame.lock_data and frame.stable and all(self.picks)):
            raise ValueError("Show the marker and outline both objects in Real mode.")
        current = rig.observe()
        if (
            not current
            or current.estimated
            or not stationary(rig)
            or not np.all(
                np.linalg.norm(centers(current.cloud) - self.centers, axis=1)
                < [0.008, 0.013]
            )
            or max(abs(np.subtract(self.start.pose, rig.pose))) > 0.85
        ):
            raise ValueError(
                "Arm or objects moved. Let them settle and recheck the path."
            )
        self.check_rest(rig)
        return current

    def check_rest(self, rig):
        state = rig.state
        if (
            state["enabled"]
            or state["claw_enabled"]
            or state.get("scan_index") is not None
            or state.get("hand_grip")
            or abs(state["loads"]["gripper"]) >= 180
        ):
            raise ValueError("Stop other controls and check the empty gripper first.")
        measured = tuple(state["positions"][k] for k in JOINTS)
        limits = (*self.encoder.limits, self.grip_bounds)
        check_range(measured, limits)
        if self.route:
            self.route.validate(measured, limits)

    def set_start(self, views):
        self.start = measured_start(views)
        self.centers = centers(self.start.cloud)

    def policy_start(self, meta, samples):
        if (
            meta["source"] == "simulation"
            or Workspace(**meta["workspace"]) != self.workspace
            or not self.start.opened
            or not samples[0].opened
        ):
            raise ValueError("Use open jaws and a real skill from this calibration.")
        # A folded or very high resting pose can be far outside the demo's
        # approach. Include the transition to its start in the checked path.
        self.staged = None
        if np.max(abs(np.subtract(self.start.pose[:5], samples[0].pose[:5]))) > 12:
            pose = [*samples[0].pose[:5], self.start.pose[5]]
            self.staged = replace(self.start, pose=pose)
        return self.staged or self.start

    def plan(self, samples, result):
        self.route, preview = compile_route(
            result,
            samples,
            self.start,
            self.workspace,
            self.encoder,
            self.grip_bounds,
            self.staged,
        )
        self.route.validate(self.route.origin, self.route.limits)
        self.samples = samples
        self.reference = self.route
        self.bottle = Bottle.fit(self.start.cloud[:1024], self.workspace.z)
        self.closed = self.decode(
            next(raw for name, raw in self.route.goals if name == "Grip")
        )[5]
        self.opening = next(
            raw for name, raw in self.route.goals if name == "Set opening"
        )
        preview["transferId"] = self.ticket
        preview["graspWidthMm"] = round(self.bottle.radius * 2000)
        preview["feedback"] = True
        return preview

    def decode(self, raw):
        return decode(raw, self.encoder, self.grip_bounds)

    def record(self, session, label, reading=None):
        rig = session.rig
        event = {
            "seconds": round(session.now - self.started, 3),
            "step": label,
            "pose": list(rig.pose),
            "goal": self.decode(self.route.goals[self.index][1]),
            "gripLoad": rig.state["loads"]["gripper"],
            "attempt": self.tries,
            "queries": self.queries,
        }
        if reading:
            event.update(
                seen=reading.kind,
                bottleMm=np.round(reading.center * 1000, 1).tolist(),
                padsMm=np.round(pads(rig.pose, self.closed) * 1000, 1).tolist(),
            )
            if reading.pad_delta is not None:
                event["cameraMinusPadMm"] = np.round(
                    reading.pad_delta * 1000, 1
                ).tolist()
        event.update(self.diagnostic)
        self.diagnostic = {}
        self.events.append(event)

    def replan(self, policy, reading):
        # This job never owns a serial connection and cannot apply a result.
        chunk = policy.horizon(self.samples, reading.observation, self.cancel)
        if self.cancel.is_set():
            raise ValueError("Physical update canceled.")
        return revise(
            self.route,
            self.index,
            self.reference,
            self.start,
            self.bottle,
            reading,
            chunk,
            self.workspace,
            self.encoder,
            self.grip_bounds,
        )

    def observe(self, session, label, frame):
        """Require three distinct, recent RGB-D frames after the stage settles."""
        rig = session.rig
        if self.since is None:
            self.since = session.now
            self.frame_seen = frame.stamp
        elapsed = session.now - self.since
        if elapsed > 10 or (elapsed > 3 and self.job is None and not self.proposed):
            raise ValueError(self.reason + " Holding. Check the bottle and camera.")
        if self.job is not None:
            session.message = "Instant Policy · Checking live update · Release to hold"
            if not self.job.done():
                return
            self.proposed = self.job.result()
            self.job = None
            self.readings.clear()
            self.frame_seen = frame.stamp
            return
        session.message = (
            f"{label} · Checking depth {len(self.readings)}/3 · Release to hold"
        )
        if frame.stamp <= self.frame_seen or not rig.history:
            return
        self.frame_seen = frame.stamp
        stamp, pose, _ = min(rig.history, key=lambda row: abs(row[0] - frame.stamp))
        if (
            abs(stamp - frame.stamp) > 0.075
            or not stationary(rig)
            or not frame.lock_data
        ):
            self.readings.clear()
            self.reason = "Waiting for steady joints, depth and the marker."
            return
        # Fitting the two printed surfaces takes longer than a servo tick.
        # Only collect independent frames at a stationary, open-jaw waypoint.
        check_tip = label in ("Set opening", "Align") and not self.proposed
        if (
            check_tip
            and self.optical_stamp is not None
            and frame.stamp - self.optical_stamp > 0.45
        ):
            for job in self.optics:
                job.cancel()
            self.optics.clear()
        if check_tip and len(self.optics) < 3:
            if not self.optics:
                self.optical_stamp = frame.stamp
            self.optics.append(
                session.pool.submit(
                    measure_open, frame, list(pose), self.bottle, self.workspace.z
                )
            )
        try:
            if self.bottle_carry is not None:
                reading = self.bottle_carry.inspect(frame, pose, self.start.cloud[1024:])
            else:
                reading = inspect(
                    frame, pose, self.bottle, self.workspace.z,
                    self.start.cloud[1024:], self.grip_origin,
                )
        except ValueError as exc:
            self.reason = str(exc)
            self.readings.clear()
            return
        if any(
            a.kind != reading.kind
            or np.linalg.norm(a.center - reading.center) > 0.005
            or frame.stamp - a.observation.stamp > 0.45
            for a in self.readings
        ):
            self.readings.clear()
        self.readings.append(reading)
        self.readings = self.readings[-3:]
        if len(self.readings) < 3:
            return
        if check_tip:
            if len(self.optics) < 3 or not all(job.done() for job in self.optics):
                session.message = "Checking the visible pads · Release to hold"
                return
            measurements = [job.result() for job in self.optics]
            self.diagnostic = {
                "step": label,
                "pose": list(pose),
                "jawChecks": [p.detail for p in measurements],
                "jawOffsetsMm": [
                    np.round(p.delta * 1000, 1).tolist()
                    for p in measurements
                    if p.delta is not None
                ],
                "deskDeltaMm": [
                    round(p.desk * 1000, 1) for p in measurements if p.delta is not None
                ],
            }
            reading.pad_delta = consistent_error([p.delta for p in measurements])
            if (
                self.workspace.pickup_fit
                and label == "Align"
                and reading.pad_delta is not None
            ):
                desk = np.median([p.desk for p in measurements if p.delta is not None])
                error = pickup_error(reading.pad_delta, desk)
                self.diagnostic["pickupErrorMm"] = round(error * 1000, 2)
                if not error < PICKUP_ERROR:
                    raise ValueError(
                        f"Pickup-height error {error * 1000:.1f} mm. Need under 5 mm. Holding open."
                    )
            if reading.pad_delta is None and label == "Align":
                self.optics.clear()
                self.reason = next(
                    (p.detail for p in measurements if p.delta is None),
                    "Open finger measurements disagree by over 4 mm.",
                )
                return
        reading.center = np.median([x.center for x in self.readings], axis=0)
        if self.proposed:
            prior = self.reference_reading
            reading.pad_delta = prior.pad_delta
            if (
                reading.kind != prior.kind
                or np.linalg.norm(reading.center - prior.center) > 0.004
                or max(
                    abs(np.subtract(reading.observation.pose, prior.observation.pose))
                )
                > 0.9
            ):
                raise ValueError("Scene changed during inference. Holding.")
        return reading

    def realign(self, session, reading):
        """Retrace the approved open-jaw descent before one corrected approach."""
        pose = session.rig.pose
        planned = self.decode(self.route.goals[self.index][1])
        actual = pads(pose, self.closed) + reading.pad_delta
        target = pads(planned, self.closed).mean(0)
        error = reading.center - actual.mean(0)[:2]
        gap = np.linalg.norm(error)
        self.diagnostic["centerErrorMm"] = np.round(error * 1000, 1).tolist()
        if gap <= 0.005:
            return False
        span = self.route.goals[self.index - 2 : self.index + 1]
        if (
            self.realigned
            or [name for name, _ in span] != ["Set opening", "Lower", "Align"]
            or self.grip_origin is not None
            or not reading.observation.opened
            or reading.kind != "table"
            or abs(session.rig.state["loads"]["gripper"]) >= 180
            or np.linalg.norm(reading.center - self.bottle.center) > 0.005
            or min(actual[:, 2]) < self.workspace.z + 0.005
            or max(actual[:, 2]) > self.workspace.z + self.bottle.height - 0.005
            or gap > 0.016
        ):
            raise ValueError(
                f"Grasp center still {gap * 1000:.0f} mm off. Holding with jaws open."
            )
        # Compensation includes encoder lag at this exact pose and the observed
        # optical offset. A fresh policy query and all route checks run up high.
        bias = actual.mean(0)[:2] - target[:2]
        if np.linalg.norm(bias) > 0.016:
            raise ValueError("Measured reach correction exceeds the reviewed path.")
        self.reach_bias = bias
        self.realigned = True
        self.diagnostic["action"] = "recenter"
        self.proposed = replace(
            self.route,
            goals=self.route.goals[: self.index + 1]
            + (
                ("Back out", span[1][1]),
                ("Recheck above", span[0][1]),
                span[0],
            ),
        )
        return True

    def decide(self, session, label, reading):
        """Return whether to advance. A miss never consumes a carry goal."""
        rig = session.rig
        next_label = (
            self.route.goals[self.index + 1][0]
            if self.index + 1 < len(self.route.goals)
            else None
        )
        if label == "Align":
            if reading.pad_delta is None:
                raise ValueError("Open fingers unverified. Holding before closing.")
            gap = jaw_clearance(rig.pose, self.workspace.z) + reading.pad_delta[2]
            self.diagnostic["visibleGapMm"] = round(float(gap * 1000), 1)
            if gap < 0.010:
                raise ValueError(
                    "Camera sees a finger too close to the table. Holding."
                )
            if self.realign(session, reading):
                return True
            check_contacts(
                replace(self.bottle, center=reading.center),
                [*rig.pose[:5], self.closed],
                self.workspace.z,
                offset=reading.pad_delta,
            )
            self.pad_bias = reading.pad_delta
        if label == "Lift":
            self.lift = reading.kind
            if self.lift == "lifted":
                self.bottle_carry = BottleCarry.attach(
                    reading, self.bottle, self.workspace.z, self.grip_origin
                )
                rig.camera.bottle_carry = self.bottle_carry
        if reading.kind == "miss":
            if (
                label not in ("Lift", "Clear rim")
                or self.lift != "miss"
                or abs(rig.state["loads"]["gripper"]) >= 180
            ):
                raise ValueError("Lost or uncertain grasp. Holding before release.")
            if self.tries >= 2:
                raise ValueError(
                    "Bottle stayed on the table twice. Holding for inspection."
                )
            if label == "Clear rim":
                # At the checked hover, use only the opening already reviewed.
                # Reacquire after opening before planning a second descent.
                current = self.route.goals[self.index][1]
                if current[:5] != self.opening[:5]:
                    raise ValueError("Retry is outside the checked hover.")
                self.proposed = replace(
                    self.route,
                    goals=self.route.goals[: self.index + 1]
                    + (("Set opening", self.opening),),
                )
                self.tries += 1
                self.grip_origin = self.lift = None
            return True
        if self.grip_origin is not None and (
            reading.kind != "lifted" or self.lift != "lifted"
        ):
            raise ValueError("Could not confirm a continuous lift. Holding.")
        if next_label in ("Lower", "Carry") or label == "Set opening":
            if not self.proposed:
                if label == "Set opening":
                    reading.reach_bias = self.reach_bias
                self.reference_reading = reading
                self.queries += 1
                self.job = session.pool.submit(self.replan, session.policy, reading)
                return False
            if label == "Set opening":
                self.bottle = replace(self.bottle, center=self.reference_reading.center)
        return True

    def confirm(self, session, owner, token, clear):
        now = time.monotonic()
        if (
            not self.route
            or self.owner
            or owner is None
            or token != self.ticket
            or clear is not True
            or session.revision != self.revision
            or now - self.created > 90
            or session.library_run
            or session.voice_state
            or session.checking_off
            or session.releasing
            or session.pad_scan
        ):
            raise ValueError("Check the real path again and confirm a clear workspace.")
        self.check_start(session)
        self.owner = owner
        self.watch = self.entered = now

    def check_clearance(self, pose, label):
        if clearance(pose, self.workspace.z) < 0.010:
            raise ValueError("Measured arm too close to table. Check clearance.")

    def drive(self, session):
        """Shared hold watchdog, countdown, serial acknowledgement and floor check."""
        now, rig = session.now, session.rig
        if not 0 <= now - self.watch < 0.24:
            raise ValueError("Lost the console heartbeat. Holding.")
        if now - self.entered > 75:
            raise ValueError("Physical run timed out. Holding.")
        frame = self.check_view(session)
        if self.started is None:
            session.remaining = max(0, 2 - (now - self.entered))
            if session.remaining:
                return
            self.check_start(session)
            rig.robot.begin_transfer(self.ticket, self.route)
            self.started = now
            return

        state = rig.state
        reply = state.get("enable_request")
        if not reply or reply["id"] != self.ticket:
            if now - self.started > 1:
                raise ValueError("Motor controller did not acknowledge the transfer.")
            return
        if not reply["ok"]:
            raise ValueError(reply["detail"])
        index = state.get("scan_index")
        if index is None:
            raise ValueError(state["message"])
        self.check_clearance(rig.pose, self.route.goals[index][0])
        return frame, state, index, self.route.goals[index][0]

    def tick(self, session):
        result = self.drive(session)
        if result is None:
            return
        rig = session.rig
        frame, state, index, label = result
        if (
            self.bottle_carry is not None
            and label != "Release"
            and not abs(rig.pose[5] - self.bottle_carry.opening) <= 1.0
        ):
            raise ValueError("Gripper opening changed after pickup. Check for a slip.")
        if (
            label in ("To start", "Approach")
            and frame.stable
            and frame.cloud is not None
        ):
            delta = np.linalg.norm(centers(frame.cloud) - self.centers, axis=1)
            if np.any(delta > [0.018, 0.025]):
                raise ValueError(
                    "An object moved during approach. Check the scene again."
                )
        session.message = f"Try {self.tries}/2 · {label} · Release to hold"
        if index == self.index and state["scan_settled"]:
            reading = None
            if label in LOOK:
                planned = tool(self.decode(self.route.goals[index][1]))[:3, 3]
                if np.linalg.norm(tool(rig.pose)[:3, 3] - planned) > 0.010:
                    raise ValueError("Measured tip missed its target. Holding.")
                reading = self.observe(session, label, frame)
                if reading is None or not self.decide(session, label, reading):
                    rig.robot.refresh_scan(self.ticket, self.index)
                    return
            if label == "Grip":
                self.grip_origin = pads(rig.pose).mean(0)
                check_contacts(
                    self.bottle, rig.pose, self.workspace.z, offset=self.pad_bias
                )
            self.record(session, label, reading)
            if label == "Over tray":
                rig.camera.bottle_carry = None
            if label == "Release":
                session.stop(
                    "Lift verified. Jaws opened over tray. Check placement. Motors holding."
                )
                return
            if self.proposed:
                self.proposed.validate(
                    self.route.origin, self.route.limits, continuation=True
                )
                rig.robot.refresh_scan(
                    self.ticket, self.index + 1, continuation=self.proposed
                )
                self.route = self.proposed
            elif index + 1 == len(self.route.goals):
                raise ValueError("No approved next move. Holding.")
            else:
                rig.robot.refresh_scan(self.ticket, self.index + 1)
            self.index += 1
            self.reset_check()
            return
        if index == self.index and self.since is not None:
            raise ValueError("Arm moved during the camera check. Holding.")
        rig.robot.refresh_scan(self.ticket, self.index)
