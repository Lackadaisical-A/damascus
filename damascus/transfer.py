"""Turn a fresh policy pick into a supervised, calibrated SO-101 route.

The twin only checks whether points are between the fingers. A physical pick
also needs a taught grasp depth, space for the carried object over the rim and
a path that fits this arm's actual encoder travel. Never execute preview JSON.
"""

import math
import time
import uuid
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from robot_control.joints import JOINTS
from robot_control.transfer import Route, check_range

from .conditioning import cycle
from .grasp_check import audit_demo, pad_points
from .pad_scan import same_view, sensor_check, stationary
from .policy import BODY, BOUNDS, KIN, tool
from .recovery import completed
from .rollout import Tabletop, geometry
from .scan_tip import geometry as jaw_mesh
from .workspace import Workspace


def centers(cloud):
    return np.median(cloud.reshape(2, -1, 3), axis=1)


@lru_cache(maxsize=24)
def hull(opening):
    points, _ = jaw_mesh(opening)
    return points[ConvexHull(points).vertices]


def clearance(pose, floor):
    """Check the swept jaw, wrist and elbow in the fitted base frame."""
    tcp = tool(pose)
    jaw = hull(round(pose[5])) @ tcp[:3, :3].T + tcp[:3, 3]
    joints = KIN.frames(dict(zip(BODY, np.deg2rad(pose[:5]), strict=True)))
    wrist = joints["wrist_flex"][0]
    elbow = joints["elbow_flex"][0]
    if (
        (jaw[:, 0].min() < 0.130 and jaw[:, 2].min() < 0.075)
        or (wrist[0] < 0.130 and wrist[2] < 0.095)
        or elbow[2] < 0.050
    ):
        raise ValueError("Path too near the base or rail. Check the raised start.")
    return min(jaw[:, 2].min(), wrist[2] - 0.045, elbow[2] - 0.045) - floor


def solve(xyz, rotation, seed):
    """Solve in the fitted model. The encoder conversion is checked separately."""

    def residual(q):
        t = tool(q)
        rv = Rotation.from_matrix(rotation.T @ t[:3, :3]).as_rotvec()
        return np.r_[t[:3, 3] - xyz, 0.030 * rv, 0.00001 * (q - seed)]

    bounds = np.rad2deg(BOUNDS) + np.array([[2], [-2]])
    fit = least_squares(residual, np.clip(seed, *bounds), bounds=bounds, max_nfev=65)
    if (
        not fit.success
        or np.linalg.norm(fit.fun[:3]) > 0.003
        or np.linalg.norm(fit.fun[3:6]) / 0.030 > math.radians(11)
    ):
        raise ValueError(
            "Angled pickup or carry is out of reach. Check object placement."
        )
    return fit.x


def shape(prediction, samples, start, floor):
    """Anchor the predicted transfer to the demonstrated part and live tray.

    Preserve the model's lateral path between corrected endpoints. Replace
    the twin's approximate close height and lateral slide with an approach,
    an isolated jaw stroke and a vertical lift before crossing the rim.
    """
    if not completed(prediction) or not start.opened or start.estimated:
        raise ValueError("Need a successful live transfer starting with open jaws.")
    if prediction["start"] != start.pose or audit_demo(samples)["problem"]:
        raise ValueError("Check the taught pickup and the live starting pose.")
    _, close, release = cycle(samples)
    demo = samples[0].cloud
    part, tray = np.split(start.cloud, 2)
    shift = centers(start.cloud) - centers(demo)
    if np.linalg.norm(shift, axis=1).max() > 0.070 or abs(shift[:, 2]).max() > 0.012:
        raise ValueError(
            "Use the same upright object and tray near their taught positions."
        )

    def spans(pts):
        return np.ptp(np.percentile(pts, [3, 97], axis=0), axis=0)

    for live, taught in zip((part, tray), np.split(demo, 2), strict=True):
        if np.any(abs(spans(live) - spans(taught)) > 0.012 + 0.25 * spans(taught)):
            raise ValueError("Object or tray size changed. Check both outlines.")
    frames = prediction["frames"]
    grab = next(i for i, f in enumerate(frames) if f["holding"])
    if (
        grab < 2
        or len(frames) - grab < 4
        or not frames[-1]["opened"]
        or any(
            f["opened"] != (i < grab or i == len(frames) - 1)
            for i, f in enumerate(frames)
        )
    ):
        raise ValueError("Need one clear predicted approach, grasp and release.")
    path = np.array([tool(f["pose"])[:3, 3] for f in frames])
    grip = tool(samples[close].pose)
    place = tool(samples[release].pose)
    pick = grip[:3, 3] + np.r_[shift[0, :2], 0.0]
    # The fixed pad is near the bottom of the finger. Leave room below it
    # for the printed tip and a tracking margin on the way into the grasp.
    pick[2] = max(pick[2], floor + 0.029)
    lo, hi = np.percentile(tray[:, :2], [3, 97], axis=0)
    rim = np.percentile(tray[:, 2], 99)
    top = max(rim, np.percentile(part[:, 2], 99))
    safe_z = max(top + 0.070, pick[2] + 0.085)
    opening = float(np.percentile([s.pose[5] for s in samples if s.opened], 95))
    closed = float(np.median([s.pose[5] for s in samples[close:release]]))
    if not (3 <= closed <= opening - 10 <= 80 and 35 <= start.pose[5] <= 95):
        raise ValueError("Check the empty jaws and the taught opening range.")
    rot = grip[:3, :3]
    q = solve(pick, rot, samples[close].pose[:5])
    local, inside = pad_points(part, tool(q))
    if inside.sum() < len(part) * 0.12:
        raise ValueError(
            "Too little measured surface between the fingers. Check the bottle."
        )
    # Aim the carried object's center at the tray interior, not the fixed pad.
    end_rot = place[:3, :3]
    offset = np.median(local @ end_rot.T, axis=0)
    drop = np.r_[(lo + hi) / 2 - offset[:2], max(safe_z, place[2, 3])]
    if (
        np.linalg.norm(path[grab, :2] - pick[:2]) > 0.055
        or np.linalg.norm(path[-1, :2] - drop[:2]) > 0.115
        or np.linalg.norm(path[-1, :2] - path[grab, :2]) < 0.060
        or np.dot(path[-1, :2] - path[grab, :2], drop[:2] - pick[:2]) <= 0
    ):
        raise ValueError(
            "Prediction disagrees with the measured transfer. Check the scene again."
        )
    high = pick.copy()
    high[2] = safe_z
    hover = solve(high, rot, q)
    mid = solve((high + pick) / 2, rot, q)
    moves = [
        ("Approach", [*hover, start.pose[5]]),
        ("Set opening", [*hover, opening]),
        ("Lower", [*mid, opening]),
        ("Align", [*q, opening]),
        ("Grip", [*q, closed]),
        ("Lift", [*mid, closed]),
        ("Clear rim", [*hover, closed]),
    ]
    carried = path[grab:]
    arc = np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(carried, axis=0), axis=1)])
    arc /= arc[-1]
    turn = Rotation.from_matrix(rot.T @ end_rot).as_rotvec()
    for t in (1 / 3, 2 / 3, 1):
        point = np.array([np.interp(t, arc, axis) for axis in carried.T])
        xyz = point + (1 - t) * (high - carried[0]) + t * (drop - carried[-1])
        xyz[2] = max(safe_z, xyz[2])
        if np.linalg.norm(xyz - ((1 - t) * high + t * drop)) > 0.032:
            raise ValueError("Irregular carry path. Check the prediction again.")
        angles = solve(
            xyz, rot @ Rotation.from_rotvec(turn * t).as_matrix(), moves[-1][1][:5]
        )
        moves.append(("Over tray" if t == 1 else "Carry", [*angles, closed]))
    moves.append(("Release", [*angles, opening]))
    return moves, rim


def compile_route(
    prediction, samples, start, workspace, encoder, grip_bounds, staged=None
):
    moves, rim = shape(prediction, samples, staged or start, workspace.z)
    if staged:
        moves.insert(0, ("To start", staged.pose))
    limits = (*encoder.limits, grip_bounds)
    origin = encoder.raw_pose(start.pose, grip_bounds)
    world = Tabletop(start, False, workspace.z)
    previous = np.asarray(start.pose)
    goals, frames = [], []
    opened = True
    minimum = math.inf
    # Inspect the same straight joint segments as the motor worker, including
    # changes in jaw shape. Render these samples rather than the raw forecast.
    for label, pose in moves:
        raw = encoder.raw_pose(pose, grip_bounds)
        check_range(raw, limits, margin=True)
        goals.append((label, raw))
        steps = max(1, math.ceil(max(abs(pose - previous)) / 1.5))
        for j, q in enumerate(np.linspace(previous, pose, steps + 1)):
            gap = clearance(q, workspace.z)
            minimum = min(minimum, gap)
            if gap < 0.018 or (
                label in ("Approach", "To start") and workspace.z + gap < rim + 0.040
            ):
                raise ValueError("Insufficient clearance above the work surface.")
            if not j:
                continue
            tcp = tool(q)
            change = j == steps and label in ("Grip", "Release")
            world.move(tcp, opened, not opened if change else opened)
            if change:
                opened = not opened
            if label in ("Carry", "Over tray", "Release") and (
                gap + workspace.z < rim + 0.020
                or (
                    not world.released
                    and np.percentile(world.part[:, 2], 1) < rim + 0.015
                )
            ):
                raise ValueError("Predicted transfer would skim the tray.")
            if j == steps or j % 4 == 0:
                frames.append(
                    dict(
                        pose=q.tolist(),
                        xyz=tcp[:3, 3].tolist(),
                        opened=opened,
                        holding=world.local is not None,
                        reachable=True,
                        **geometry(world.cloud, False),
                    )
                )
        previous = np.asarray(pose)
    lo, hi = np.percentile(world.tray[:, :2], [3, 97], axis=0)
    left, right = np.percentile(world.part[:, :2], [3, 97], axis=0)
    if not (
        world.released
        and world.over_tray
        and np.all(left > lo + 0.004)
        and np.all(right < hi - 0.004)
    ):
        raise ValueError("Predicted object does not fit inside the tray at release.")
    preview = dict(
        start=start.pose,
        origin=tool(start.pose)[:3, 3].tolist(),
        frames=frames,
        reason="over_tray",
        attempts=prediction.get("attempts"),
        clearanceMm=int(minimum * 1000),
        **geometry(start.cloud, False),
    )
    return Route(origin, tuple(goals), limits), preview


class Transfer:
    """One expiring plan built off-thread, authorized once by the visible tab."""

    def __init__(self, session, start):
        rig = session.rig
        frame = sensor_check(rig)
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
        self.centers = centers(start.cloud)
        self.start = start
        self.created = time.monotonic()
        self.check_start(session)

    def check_view(self, session):
        rig = session.rig
        if not rig or not rig.online or not session.policy.ready:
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
        preview["transferId"] = self.ticket
        return preview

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

    def tick(self, session):
        now, rig = session.now, session.rig
        if not 0 <= now - self.watch < 0.24 or now - self.entered > 75:
            raise ValueError("Physical run timed out or lost the held button.")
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
        if clearance(rig.pose, self.workspace.z) < 0.010:
            raise ValueError("Measured arm too close to table. Check clearance.")
        label = self.route.goals[index][0]
        if (
            label in ("To start", "Approach", "Set opening")
            and frame.stable
            and frame.cloud is not None
        ):
            delta = np.linalg.norm(centers(frame.cloud) - self.centers, axis=1)
            if np.any(delta > [0.018, 0.025]):
                raise ValueError(
                    "An object moved during approach. Check the scene again."
                )
        session.message = (
            f"{index + 1}/{len(self.route.goals)} · {label} · Release to hold"
        )
        if index == self.index and state["scan_settled"]:
            if label in ("Align", "Over tray"):
                goal = self.route.goals[index][1]
                angles = [
                    math.degrees((tick - zero) / slope)
                    for tick, (zero, slope) in zip(
                        goal[:5], self.encoder.affine, strict=True
                    )
                ]
                planned = tool(self.encoder.pose(angles))[:3, 3]
                if np.linalg.norm(tool(rig.pose)[:3, 3] - planned) > 0.010:
                    raise ValueError(
                        "Measured tip missed its target. Jaw stroke canceled."
                    )
            if index + 1 == len(self.route.goals):
                session.stop("Route finished. Check the placement. Motors are holding.")
                return
            self.index += 1
        rig.robot.refresh_scan(self.ticket, self.index)
