"""Turn a fresh policy pick into a supervised, calibrated SO-101 route.

The policy proposes the transfer. A physical pick also needs a taught grasp depth, space for the carried object over the rim and
a path that fits this arm's actual encoder travel. Never execute preview JSON.
"""

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from robot_control.transfer import Route, check_range

from .bottle import Bottle, centered_pick, check_contacts, pads
from .conditioning import cycle
from .encoder import swept_poses
from .grasp_check import audit_demo, pad_points
from .policy import BODY, BOUNDS, KIN, tool
from .recovery import completed
from .rollout import Tabletop, geometry
from .scan_tip import geometry as jaw_mesh


def centers(cloud):
    return np.median(cloud.reshape(2, -1, 3), axis=1)


@lru_cache(maxsize=24)
def hull(opening):
    points, _ = jaw_mesh(opening)
    return points[ConvexHull(points).vertices]


def jaw_clearance(pose, floor):
    tcp = tool(pose)
    jaw = hull(round(pose[5])) @ tcp[:3, :3].T + tcp[:3, 3]
    if jaw[:, 0].min() < 0.130 and jaw[:, 2].min() < 0.075:
        raise ValueError("Path too near the base or rail. Check the raised start.")
    return float(jaw[:, 2].min() - floor)


def clearance(pose, floor):
    """Check the swept jaw, wrist and elbow in the fitted base frame."""
    gap = jaw_clearance(pose, floor)
    joints = KIN.frames(dict(zip(BODY, np.deg2rad(pose[:5]), strict=True)))
    wrist = joints["wrist_flex"][0]
    elbow = joints["elbow_flex"][0]
    if (
        (wrist[0] < 0.130 and wrist[2] < 0.095)
        or elbow[2] < 0.050
    ):
        raise ValueError("Path too near the base or rail. Check the raised start.")
    return min(gap, wrist[2] - 0.045 - floor, elbow[2] - 0.045 - floor)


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
    bottle = Bottle.fit(part, floor)
    # Reserve additional clearance for the printed tip and measured lag on
    # tall bottles. Leave the upper contact margin below the measured top.
    # This height is checked and shown in the preview before any movement.
    pick[2] = max(pick[2], floor + np.clip(bottle.height - 0.009, 0.029, 0.038))
    lo, hi = np.percentile(tray[:, :2], [3, 97], axis=0)
    rim = np.percentile(tray[:, 2], 99)
    top = max(rim, np.percentile(part[:, 2], 99))
    safe_z = max(top + 0.070, pick[2] + 0.085)
    opening = float(np.percentile([s.pose[5] for s in samples if s.opened], 95))
    closed = float(np.median([s.pose[5] for s in samples[close:release]]))
    if not (3 <= closed <= opening - 10 <= 80 and 35 <= start.pose[5] <= 95):
        raise ValueError("Check the empty jaws and the taught opening range.")
    rot = grip[:3, :3]
    q, pick = centered_pick(
        bottle, pick, rot, samples[close].pose[:5], closed, floor, solve
    )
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
    return check_moves(
        moves, rim, start, workspace, encoder, grip_bounds, prediction.get("attempts")
    )


def check_moves(moves, rim, start, workspace, encoder, grip_bounds, attempts=None):
    limits = (*encoder.limits, grip_bounds)
    origin = encoder.raw_pose(start.pose, grip_bounds)
    world = Tabletop(start, False, workspace.z)
    bottle = Bottle.fit(world.part, workspace.z)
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
        segment = swept_poses(previous, pose, steps, encoder)
        steps = len(segment) - 1
        for j, q in enumerate(segment):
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
            if change and label == "Grip":
                check_contacts(bottle, q, workspace.z)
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
        attempts=attempts,
        clearanceMm=int(minimum * 1000),
        bottleFit=True,
        **geometry(start.cloud, False),
    )
    return Route(origin, tuple(goals), limits), preview


def decode(raw, encoder, grip_bounds):
    angles = [
        math.degrees((v - zero) / slope)
        for v, (zero, slope) in zip(raw[:5], encoder.affine, strict=True)
    ]
    lo, hi = grip_bounds
    return [*encoder.pose(angles), 100 * (raw[5] - lo) / (hi - lo)]


def steer(chunk, observation, nominal):
    """Accept only progress towards the next checked approach/carry waypoint.

    The network emits relative actions already transformed into base_link by
    the WSL worker. Discard any horizon past a jaw change. The SO-101 has
    five arm axes, so retain the checked orientation, vertical envelope and
    endpoint and bound the intermediate lateral correction to 6 mm.
    """
    current = tool(observation.pose)[:3, 3]
    target = tool(nominal)
    direction = target[:3, 3] - current
    length = np.linalg.norm(direction)
    if length < 0.004:
        return nominal
    direction /= length
    best = 0.003
    change = None
    for action, opened in zip(chunk["targets"], chunk["grips"], strict=True):
        if bool(opened) != observation.opened:
            break
        a = np.asarray(action)
        if a.shape != (4, 4) or not np.isfinite(a).all():
            raise ValueError("Invalid live policy action.")
        delta = a[:3, 3] - current
        forward = float(delta @ direction)
        cross = delta - forward * direction
        if (
            forward > best
            and np.linalg.norm(cross) < 0.048
            and forward < length + 0.032
        ):
            best, change = forward, cross
    if change is None:
        raise ValueError("Live policy disagreed with the next move. Check the scene.")
    xy = change[:2]
    xyz = target[:3, 3].copy()
    xyz[:2] += xy * min(1, 0.006 / max(np.linalg.norm(xy), 1e-9))
    q = solve(xyz, target[:3, :3], nominal[:5])
    return [*q, nominal[5]]


def revise(
    route, index, reference, start, bottle, reading, chunk, workspace, encoder, bounds
):
    """Recheck the full transfer from hover. Never replace an executed goal."""
    opening = next(
        i for i, (name, _) in enumerate(reference.goals) if name == "Set opening"
    )
    moves = [
        (name, decode(raw, encoder, bounds))
        for name, raw in reference.goals[opening + 1 :]
    ]
    hover = decode(reference.goals[opening][1], encoder, bounds)
    floor = workspace.z
    obs = reading.observation
    if obs.opened:
        if np.linalg.norm(bottle.center - reading.center) > 0.014:
            raise ValueError("Bottle moved outside the checked pickup area.")
        # Anchor the next approach to the newly seen wall. Keep the full
        # measured starting surface for swept clearance, even if partly hidden.
        low = tool(moves[1][1])
        closed = moves[2][1][5]
        # Only consistent camera measurements can shift the model, and only
        # horizontally. The model still receives the unmodified RGB-D cloud.
        bias = reading.pad_delta[:2] if reading.pad_delta is not None else np.zeros(2)
        if reading.reach_bias is not None:
            # A measured low-pose error already includes the camera offset.
            # Use it once in place of the hover estimate, never sum the two.
            bias = reading.reach_bias
        updated = replace(bottle, center=reading.center - bias)
        q, pick = centered_pick(
            updated, low[:3, 3], low[:3, :3], moves[1][1][:5], closed, floor, solve
        )
        half = solve((tool(hover)[:3, 3] + pick) / 2, low[:3, :3], moves[0][1][:5])
        moves[:4] = [
            ("Lower", [*half, hover[5]]),
            ("Align", [*q, hover[5]]),
            ("Grip", [*q, closed]),
            ("Lift", [*half, closed]),
        ]
        cursor = 0
        shift = updated.center - Bottle.fit(start.cloud[:1024], floor).center
    else:
        # The measured lift has already been checked. Keep every previously
        # executed segment unchanged, including any earlier policy correction.
        cursor = next(i for i, (name, _) in enumerate(moves) if name == "Carry")
        if route.goals[index][0] == "Carry":
            cursor += 1
        moves[:cursor] = [
            (label, decode(raw, encoder, bounds))
            for label, raw in route.goals[index + 1 - cursor : index + 1]
        ]
        if [n for n, _ in moves[:cursor]] != [
            n for n, _ in reference.goals[opening + 1 : opening + 1 + cursor]
        ]:
            raise ValueError("Unexpected transfer checkpoint.")
        # Reuse the already checked object-to-gripper relationship for the
        # projected carry, independent of any change in visibility.
        shift = (
            pads(moves[2][1]).mean(0)[:2] - Bottle.fit(start.cloud[:1024], floor).center
        )
    label, nominal = moves[cursor]
    if label not in ("Lower", "Carry"):
        raise ValueError("Cannot revise a jaw stroke.")
    moves[cursor] = (label, steer(chunk, obs, nominal))
    for (_, pose), (_, raw) in zip(moves, reference.goals[opening + 1 :], strict=True):
        old = decode(raw, encoder, bounds)
        if (
            np.linalg.norm(tool(old)[:3, 3] - tool(pose)[:3, 3]) > 0.016
            or max(abs(np.subtract(pose[:5], old[:5]))) > 10
        ):
            raise ValueError("Live adjustment left the reviewed path.")
    cloud = start.cloud.copy()
    cloud[:1024, :2] += shift
    origin = replace(start, pose=hover, cloud=cloud)
    rim = np.percentile(cloud[1024:, 2], 99)
    checked, _ = check_moves(moves, rim, origin, workspace, encoder, bounds)
    prior = checked.goals[cursor - 1][1] if cursor else checked.origin
    if prior != route.goals[index][1]:
        raise ValueError("Replanned segment does not start at the current goal.")
    return replace(route, goals=route.goals[: index + 1] + checked.goals[cursor:])
