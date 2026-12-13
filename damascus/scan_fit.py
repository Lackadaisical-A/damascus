"""Check the fixed route and fit the saved planar marker frame to pad observations."""

import math
from dataclasses import replace
from itertools import product

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from robot_control.pose_scan import (
    HOLDOUT,
    MIN_START_ROLL,
    PICKUP_POSES,
    PICKUP_STOPS,
    scan_poses,
)

from .encoder import reach_pose, reach_weight, swept_poses
from .pad_detector import project
from .policy import BODY, BOUNDS, KIN, tool
from .workspace import OFFSET_LIMITS, REACH_LIMIT

# Conservative local bounds in gripper_frame_joint, including an open jaw.
JAW = np.array(list(product([-0.114, 0.03], [-0.03, 0.03], [-0.105, 0.011])))
# A second check in measured coordinates after closure. The closed CAD
# envelope reaches -38.4 mm on local X, including the motor housing.
CLOSED = np.array(list(product([-0.060, 0.03], [-0.03, 0.03], [-0.105, 0.011])))
MIN_MATCHES = 7

# Only for reading measurements acquired before the five stops were raised.
# These values never enter a motion permit or a new path check.
PRIOR_PICKUP = (
    PICKUP_POSES[:1]
    + (
        ("Pickup inner", (10, 44, 37, -44, 23)),
        ("Pickup center", (16, 48, 35, -47, 24)),
        ("Pickup low", (16, 55, 28, -48, 24)),
        ("Pickup outer", (21, 50, 31, -46, 26)),
        ("Pickup side", (10, 49, 34, -44, 27)),
    )
    + PICKUP_POSES[6:]
)


class CorrectionLimit(ValueError):
    """A coefficient hit its bound. This is not an accepted fit."""


def start_issue(start):
    q = np.asarray(start, dtype=float)
    if q.shape != (5,) or not np.isfinite(q).all():
        return "Waiting for five measured joint angles."
    # Allow a restart from the preceding route's two lifted poses. The
    # entire segment back onto the table still passes the clearance checks.
    extended = (
        np.max(abs(q[:4] - [15, 63, -38, -13])) < 4
        # Accept measured starts from the old positive roll for recovery.
        # No new goal goes beyond 55 degrees.
        and MIN_START_ROLL < q[4] < 149
    )
    # A stop on High right can settle a few degrees below the target under
    # gravity. Restrict this recovery to the neighborhood of the known pose.
    recovery = np.all(abs(q - [27, 55, -23, -8, -35]) < [4, 6, 4, 4, 4])
    if extended or recovery:
        return ""
    bounds = ((-53, 43), (-56, 59), (-46, 42), (-40, 79), (MIN_START_ROLL, 152))
    labels = ("Base turn", "Shoulder", "Elbow", "Wrist bend", "Wrist roll")
    outside = [
        f"{name} {value:.0f}° → {low + 1}…{high - 1}°"
        for name, value, (low, high) in zip(labels, q, bounds, strict=True)
        if not low < value < high
    ]
    return " · ".join(outside)


def path_check(
    start, workspace, projection, encoder=None, opening=100, *, pickup=False
):
    issue = start_issue(start)
    if issue:
        raise ValueError("Start with the gripper raised and facing forward. " + issue)
    # Preserve the original path checks in controller coordinates as well as
    # checking every interpolated position in the calibrated visual frame.
    nominal = math.inf
    if encoder:
        _, nominal = path_check(start, workspace, projection, pickup=pickup)
    q = np.asarray(encoder.pose(start) if encoder else start, dtype=float)
    points = []
    clearance = math.inf
    low, high = np.rad2deg(BOUNDS)
    for label, goal in scan_poses(pickup):
        goal = np.array(encoder.pose(goal) if encoder else goal)
        steps = math.ceil(np.max(abs(q - goal)) / 1.5)
        for index, angles in enumerate(swept_poses(q, goal, steps, encoder)):
            if np.any(angles <= low + 4) or np.any(angles >= high - 4):
                raise ValueError("Path approaches a joint limit.")
            fr = KIN.frames(dict(zip(BODY, np.deg2rad(angles))))
            wrist = np.array(fr["wrist_flex"][0])
            elbow = np.array(fr["elbow_flex"][0])
            t = tool(angles)
            closing = not points and index == 0 and opening > 4.5
            box = CLOSED if encoder and not closing else JAW
            corners = box @ t[:3, :3].T + t[:3, 3]
            gap = (
                min(corners[:, 2].min(), wrist[2] - 0.043, elbow[2] - 0.043)
                - workspace.z
            )
            if gap < 0.065:
                raise ValueError(
                    "Insufficient modeled table clearance. Check the raised start pose and base drop."
                )
            if (corners[:, 0].min() < 0.129 and corners[:, 2].min() < 0.112) or (
                wrist[0] < 0.13 and wrist[2] < 0.14
            ):
                raise ValueError(
                    "Path too close to the base or rail. Start with the gripper farther forward."
                )
            clearance = min(clearance, gap)
        q = goal
        (u, v), _ = project(projection, tool(q)[:3, 3])
        if not 68 <= u <= 1212 or not 68 <= v <= 652:
            raise ValueError(
                f"{label} would approach the image edge. Reframe and realign first."
            )
        points.append([round(u, 1), round(v, 1)])
    return points, min(nominal, int(clearance * 1000))


def adjust(points, workspace, delta):
    """Express old base points through a candidate camera-to-base calibration."""
    x, y, yaw = delta
    c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    marker = np.array(workspace.origin)
    return (points - marker - np.array([x, -y, 0]) / 1000) @ np.array(
        [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    ) + marker


def offset_model(observations):
    """Cache the URDF axes. Apply rotations from the wrist back to the shoulder.

    Pan zero and camera heading are degenerate. Keep pan, table height, link
    lengths and the physical encoder scales fixed throughout the fit.
    """
    frames = [
        KIN.frames(dict(zip(BODY, np.deg2rad(q[:5]), strict=True)))
        for q, _ in observations
    ]
    joints = []
    for name in BODY[1:]:
        centers, quats = zip(*(frame[name] for frame in frames))
        axes = Rotation.from_quat(np.roll(quats, -1, axis=1)).as_matrix()[:, :, 2]
        joints.append((np.array(centers), axes))

    def rotate(points, offsets):
        for (center, axes), deg in zip(
            reversed(joints), reversed(offsets), strict=True
        ):
            rot = Rotation.from_rotvec(axes * np.deg2rad(deg))
            points = center + rot.apply(points - center)
        return points

    return rotate


def enough_angles(poses):
    # Different apparent roll angles alone cannot distinguish the contact
    # point from a camera shift. Require the actual same-wrist roll pair.
    return (
        len(poses) >= 10
        and np.all(np.ptp(poses[:, 1:4], axis=0) > [12, 18, 28])
        and any(
            abs(a[4] - b[4]) > 70 and np.max(abs(a[:4] - b[:4])) < 2
            for i, a in enumerate(poses)
            for b in poses[:i]
        )
    )


def solve(observations, workspace, projection, encoder=None):
    """The original route can initialize offsets but cannot refine them."""
    try:
        return _solve(observations, workspace, projection)
    except ValueError:
        if (
            not encoder
            or encoder.offsets
            or len(observations) < 10
            or not all(
                len(q) == 6 and 0 <= q[5] <= 4.5 and len(p) == 5
                for q, p in observations
            )
            or not enough_angles(np.array([q for q, _ in observations]))
        ):
            raise
    return _solve(observations, workspace, projection, encoder)


def solve_pickup(
    observations, workspace, projection, encoder, indices, prior_route=False
):
    """Fit corrected encoder readings, reserving an entire stop for validation."""
    if (
        not encoder
        or not encoder.offsets
        or encoder.key != workspace.encoder_id
        or encoder.offsets != workspace.model_offsets
        or encoder.reach_trim != workspace.reach_trim
        or len(observations) != len(indices)
        or list(indices) != sorted(set(indices))
        or not all(0 <= i < len(PICKUP_POSES) for i in indices)
    ):
        raise ValueError("Use a fresh pickup scan with this arm's saved encoder model.")
    if HOLDOUT not in indices:
        raise ValueError(
            "Missing the independent Pickup low observation. Keep the tips visible."
        )
    train = []
    near = []
    route = PRIOR_PICKUP if prior_route else PICKUP_POSES
    for i, (pose, point) in zip(indices, observations, strict=True):
        if (
            len(pose) != 6
            or not 0 <= pose[5] <= 4.5
            or len(point) != 5
            or not np.isfinite([*pose, *point]).all()
            or np.max(abs(np.subtract(pose[:5], encoder.pose(route[i][1])))) > 8
        ):
            raise ValueError(
                "Need synchronized closed-jaw depth at each confirmed stop."
            )
        if i == HOLDOUT:
            held_pose, held_point = np.array(pose), np.array(point[2:])
        else:
            train.append((pose, point))
            near.append(PICKUP_POSES[i] in PICKUP_STOPS)
    if sum(near) < 3:
        raise ValueError(
            "Need three more pickup-area matches in addition to Pickup low."
        )
    if not enough_angles(np.array([q for q, _ in train])):
        raise ValueError("Need ten other matches including both wrist rolls.")
    # Select the model on training stops only. Never use Pickup low to
    # choose a model, to discard points, or to retry a failed cross-check.
    try:
        proposal, report = _solve(
            train, workspace, projection, encoder, near=np.array(near)
        )
    except CorrectionLimit as exc:
        proposal, report = _solve(
            train, workspace, projection, encoder, near=np.array(near), reach=True
        )
        report["fixedLimit"] = str(exc)
    train_indices = [i for i in indices if i != HOLDOUT]
    report["excluded"] = [
        route[train_indices[i]][0] for i in report.pop("excludedRows")
    ]
    # Use the actual rounded values that would be persisted, including the
    # old offsets exactly once. Do not feed this result back into the solver.
    delta = np.subtract(proposal.model_offsets, encoder.offsets)
    old_tip = tool(held_pose)[:3, 3]
    base = reach_pose(held_pose, encoder.reach_trim, inverse=True)
    refined = reach_pose(base, proposal.reach_trim)
    tip = tool(np.add(refined, [0, *delta, 0]))[:3, 3]
    predicted = adjust(
        tip,
        workspace,
        (
            proposal.forward - workspace.forward,
            proposal.right - workspace.right,
            proposal.yaw - workspace.yaw,
        ),
    )
    gap = float(np.linalg.norm(predicted - held_point) * 1000)
    if not gap < 5:
        raise ValueError(f"Independent Pickup low error {gap:.1f} mm. Need under 5 mm.")
    report.update(
        pickupBeforeMm=round(float(np.linalg.norm(old_tip - held_point) * 1000), 1),
        pickupMm=round(gap, 2),
    )
    return replace(proposal, pickup_fit=True), report


def reach_model(observations, trim):
    """Two fitted coefficients across the measured sweep, with fixed joint zeros."""
    # Poses include any previous correction. Cache the world axes at each
    # measured pose and apply only the change in lift followed by pan.
    weights = np.array([reach_weight(q[0], trim) for q, _ in observations])
    frames = [
        KIN.frames(dict(zip(BODY, np.deg2rad(q[:5]), strict=True)))
        for q, _ in observations
    ]
    joints = []
    for name in BODY[:2]:
        centers, quats = zip(*(frame[name] for frame in frames))
        axes = Rotation.from_quat(np.roll(quats, -1, axis=1)).as_matrix()[:, :, 2]
        joints.append((np.array(centers), axes * weights[:, None]))

    def rotate(points, correction):
        for (center, axis), angle in zip(
            reversed(joints), reversed(correction), strict=True
        ):
            points = center + Rotation.from_rotvec(axis * angle, degrees=True).apply(
                points - center
            )
        return points

    return rotate, weights


def _solve(
    observations, workspace, projection, encoder=None, *, near=None, reach=False
):
    if len(observations) < MIN_MATCHES:
        raise ValueError(
            f"The camera confirmed the tip at {len(observations)} stops. Alignment needs {MIN_MATCHES}."
        )
    points = np.array([tool(pose)[:3, 3] for pose, _ in observations])
    readings = np.asarray([point for _, point in observations], dtype=float)
    if (
        readings.ndim != 2
        or readings.shape[1] not in (2, 5)
        or not np.isfinite(points).all()
        or not np.isfinite(readings).all()
    ):
        raise ValueError("Invalid pose observations.")
    # Older reports store pixels alone. Every new powered scan includes
    # independent XYZ observations from the aligned depth stream.
    pixels = readings[:, :2]
    metric = readings.shape[1] == 5
    observed = readings[:, 2:]
    bounds = np.array([85.0, 85.0, 14.0])
    scales = [30, 30, 5]
    labels = ["Forward", "Right", "Heading"]
    if reach:
        rotate, weights = reach_model(observations, encoder.reach_trim)
        bounds = np.r_[bounds, REACH_LIMIT, REACH_LIMIT]
        scales += [2, 2]
        labels += ["Pan correction", "Lift correction"]
    elif encoder:
        rotate = offset_model(observations)
        bounds = np.r_[bounds, OFFSET_LIMITS]
        scales += [4, 4, 4, 40]
        labels += ["Lift", "Elbow", "Wrist bend", "Wrist roll"]
    zero = np.zeros_like(bounds)
    lower, upper = -bounds, bounds.copy()
    if reach:
        prior = np.array(encoder.reach_trim or (0, 0))
        lower[3:] -= prior
        upper[3:] -= prior
        lower[4] = max(lower[4], -OFFSET_LIMITS[0] - encoder.offsets[0] - prior[1])
        upper[4] = min(upper[4], OFFSET_LIMITS[0] - encoder.offsets[0] - prior[1])
    elif encoder and encoder.offsets:
        # Pose measurements already include the prior. Constrain both the
        # incremental update and the absolute model saved after review.
        step = np.array([5, 5, 6, 12])
        lower[3:] = np.maximum(-step, lower[3:] - encoder.offsets)
        upper[3:] = np.minimum(step, upper[3:] - encoder.offsets)

    # In the reach fit, one pixel and a millimetre have comparable weight.
    # A large error along the camera ray can have almost no pixel residual.
    metric_scale = 1000 if reach else 400

    def residuals(delta):
        tips = rotate(points, delta[3:]) if encoder else points
        model = adjust(tips, workspace, delta[:3])
        image = project(projection, model)[0] - pixels
        if metric:
            return np.column_stack((image, (model - observed) * metric_scale))
        return image

    def errors(delta):
        residual = residuals(delta)
        return np.linalg.norm(residual[:, :2], axis=1), np.linalg.norm(
            residual[:, 2:], axis=1
        ) * (1000 / metric_scale)

    def optimize(rows, seed):
        def cost(d):
            data = residuals(d)[rows].ravel()
            # Penalize unnecessary zero shifts. Roll has a far shorter lever
            # arm than the three flex joints. Never change a servo register.
            if reach:
                return np.r_[data, d[3:]]
            return np.r_[data, d[3:] * [0.8, 0.8, 0.8, 0.04]] if encoder else data

        fit = least_squares(
            cost,
            seed,
            bounds=(lower, upper),
            x_scale=scales,
            loss="soft_l1",
            f_scale=4,
            max_nfev=80,
        )
        if not fit.success:
            raise ValueError(
                "Alignment did not converge. Check the marker and pad visibility."
            )
        limited = (fit.x <= lower + 0.1) | (fit.x >= upper - 0.1)
        if limited.any():
            details = ", ".join(
                f"{labels[i]} {fit.x[i]:+.1f}{' mm' if i < 2 else '°'}"
                for i in np.flatnonzero(limited)
            )
            raise CorrectionLimit(f"Correction limit reached · {details}")
        return fit.x

    if metric:
        vertical = 1000 * (observed[:, 2] - points[:, 2])
        if abs(np.median(vertical)) > 16:
            raise ValueError(
                f"Camera tip is {abs(np.median(vertical)):.0f} mm {'above' if np.median(vertical) > 0 else 'below'} the model (median). "
                "A base shift cannot fix height. Verify table drop and arm joint zeros."
            )
    initial = optimize(slice(None), zero)
    initial_px, initial_mm = errors(initial)
    mask = (initial_px < 12) & (initial_mm < 22)
    if mask.sum() < max(MIN_MATCHES, 0.75 * len(observations)):
        raise ValueError(
            "Poses disagree. Check finger visibility, base drop and joint calibration."
        )
    spread = np.ptp(points[mask], axis=0)
    if near is not None and (near & mask).sum() < 3:
        raise ValueError(
            "Need three consistent pickup-area measurements plus Pickup low."
        )
    if reach and (
        (weights[mask] <= 0.2).sum() < 3
        or (weights[mask] >= 0.8).sum() < 3
        or ((weights[mask] > 0.2) & (weights[mask] < 0.8)).sum() < 2
    ):
        raise ValueError(
            "Need reliable matches across both ends and the middle of the sweep."
        )
    if encoder and not enough_angles(np.array([q for q, _ in observations])[mask]):
        raise ValueError("Need ten consistent 3D poses including both wrist rolls.")
    if spread[0] < 0.055 or spread[1] < 0.115 or spread[2] < 0.043:
        raise ValueError(
            "Not enough independent viewpoints. Keep both sides and heights visible."
        )
    solution = optimize(mask, initial)
    before, before_mm = (v[mask] for v in errors(zero))
    after, after_mm = (v[mask] for v in errors(solution))
    # Leave one pose out at a time. A bad yaw fit often looks good at the center.
    held = []
    held_mm = []
    for row in np.flatnonzero(mask):
        subset = mask.copy()
        subset[row] = False
        test = optimize(subset, zero)
        stability = [1, 1] if reach else [3, 4, 4, 18]
        if encoder and np.any(abs(test[3:] - solution[3:]) > stability):
            raise ValueError("Model offsets depend too much on a single pose.")
        px, mm = errors(test)
        held.append(px[row])
        held_mm.append(mm[row])
    if metric and (
        np.median(held_mm) > 12
        or max(held_mm) > 23
        or np.median(held_mm) >= np.median(before_mm)
    ):
        raise ValueError(
            f"Depth cross-check failed. Held-out median {np.median(held_mm):.1f} mm. Verify the pad view and joint calibration."
        )
    if reach and (
        np.median(held_mm) >= 0.7 * np.median(before_mm)
        or max(held_mm) > 12
        or np.median(np.array(held_mm)[near[mask]]) >= 5
    ):
        raise ValueError(
            "The pickup correction did not generalize across the sweep. Check pad visibility."
        )
    if np.median(held) > 6 or max(held) > 13 or np.median(after) > 5:
        raise ValueError(
            "Cross-check failed. A single base correction cannot explain the measured offsets."
        )
    if np.median(before) < 4 and near is None:
        raise ValueError(
            "Alignment already agrees within 4 px. Kept current measurements."
        )
    pixel_limit = 0.7 * np.median(before)
    if near is not None and np.median(held_mm) < 0.7 * np.median(before_mm):
        pixel_limit = max(pixel_limit, min(4, np.median(before) + 0.5))
    if np.median(held) > pixel_limit:
        raise ValueError(
            "Too little improvement on independent poses. Kept current measurements."
        )
    dx, dy, yaw = solution[:3]
    updated = replace(
        workspace,
        forward=round(float(workspace.forward + dx), 2),
        right=round(float(workspace.right + dy), 2),
        yaw=round(float((workspace.yaw + yaw + 180) % 360 - 180), 3),
    )
    report = {
        "used": int(mask.sum()),
        "before": round(float(np.median(before)), 1),
        "after": round(float(np.median(after)), 1),
        "held": round(float(np.median(held)), 1),
        "worst": round(float(max(held)), 1),
        "forward": updated.forward,
        "right": updated.right,
        "yaw": updated.yaw,
    }
    if metric:
        report.update(
            beforeMm=round(float(np.median(before_mm)), 1),
            afterMm=round(float(np.median(after_mm)), 1),
            heldMm=round(float(np.median(held_mm)), 1),
            worstMm=round(float(max(held_mm)), 1),
        )
    if reach:
        trim = tuple(round(float(v), 4) for v in prior + solution[3:])
        updated = replace(updated, reach_trim=trim, pickup_fit=True)
        report.update(reachTrim=list(trim))
    elif encoder:
        prior = encoder.offsets or (0, 0, 0, 0)
        offsets = tuple(round(float(v), 4) for v in solution[3:] + prior)
        updated = replace(updated, model_offsets=offsets, encoder_id=encoder.key)
        report.update(modelOffsets=list(offsets))
    if near is not None:
        report.update(pickupCount=int((mask & near).sum()))
        report["excludedRows"] = np.flatnonzero(~mask).tolist()
    return updated, report
