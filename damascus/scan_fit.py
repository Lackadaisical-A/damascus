"""Check the fixed route and fit the saved planar marker frame to pad observations."""

import math
from dataclasses import replace
from itertools import product

import numpy as np
from scipy.optimize import least_squares

from robot_control.pose_scan import MIN_START_ROLL, POSES

from .pad_detector import project
from .policy import BODY, BOUNDS, KIN, tool

# Conservative local bounds in gripper_frame_joint, including an open jaw.
JAW = np.array(list(product([-0.114, 0.03], [-0.03, 0.03], [-0.105, 0.011])))
MIN_MATCHES = 7


def start_issue(start):
    q = np.asarray(start, dtype=float)
    if q.shape != (5,) or not np.isfinite(q).all():
        return "Waiting for five measured joint angles."
    # A stop during the extended wrist roll leaves lift above the usual
    # start range. Only admit that known corridor. Check the entire new
    # segment to Front against the same clearance and joint tests below.
    extended = (
        np.max(abs(q[:4] - POSES[5][1][:4])) < 4
        # Accept measured starts from the old positive roll for recovery.
        # No new goal goes beyond 55 degrees.
        and MIN_START_ROLL < q[4] < 149
    )
    # A stop on High right can settle a few degrees below the target under
    # gravity. Restrict this recovery to the neighborhood of the known pose.
    recovery = np.all(abs(q - POSES[7][1]) < [4, 6, 4, 4, 4])
    if extended or recovery:
        return ""
    bounds = ((-28, 43), (-56, 59), (-46, 42), (-40, 79), (MIN_START_ROLL, 152))
    labels = ("Base turn", "Shoulder", "Elbow", "Wrist bend", "Wrist roll")
    outside = [
        f"{name} {value:.0f}° → {low + 1}…{high - 1}°"
        for name, value, (low, high) in zip(labels, q, bounds, strict=True)
        if not low < value < high
    ]
    return " · ".join(outside)


def path_check(start, workspace, projection):
    issue = start_issue(start)
    if issue:
        raise ValueError("Start with the gripper raised and facing forward. " + issue)
    q = np.asarray(start, dtype=float)
    points = []
    clearance = math.inf
    low, high = np.rad2deg(BOUNDS)
    for label, goal in POSES:
        goal = np.array(goal)
        steps = math.ceil(np.max(abs(q - goal)) / 1.5)
        for angles in np.linspace(q, goal, steps + 1):
            if np.any(angles <= low + 4) or np.any(angles >= high - 4):
                raise ValueError("Path approaches a joint limit.")
            fr = KIN.frames(dict(zip(BODY, np.deg2rad(angles))))
            wrist = np.array(fr["wrist_flex"][0])
            elbow = np.array(fr["elbow_flex"][0])
            t = tool(angles)
            corners = JAW @ t[:3, :3].T + t[:3, 3]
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
    return points, int(clearance * 1000)


def adjust(points, workspace, delta):
    """Express old base points through a candidate camera-to-base calibration."""
    x, y, yaw = delta
    c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    marker = np.array(workspace.origin)
    return (points - marker - np.array([x, -y, 0]) / 1000) @ np.array(
        [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    ) + marker


def solve(observations, workspace, projection):
    """Only fit forward/right/yaw. No attempt to fit ambiguous servo zeros."""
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

    def residuals(delta):
        model = adjust(points, workspace, delta)
        image = project(projection, model)[0] - pixels
        if metric:
            # Give 10 mm of surface registration error the weight of 4 px.
            return np.column_stack((image, (model - observed) * 400))
        return image

    def errors(delta):
        residual = residuals(delta)
        return np.linalg.norm(residual[:, :2], axis=1), np.linalg.norm(
            residual[:, 2:], axis=1
        ) * 2.5

    def optimize(rows, seed):
        fit = least_squares(
            lambda d: residuals(d)[rows].ravel(),
            seed,
            bounds=(-bounds, bounds),
            x_scale=[30, 30, 5],
            loss="soft_l1",
            f_scale=4,
            max_nfev=80,
        )
        if not fit.success or np.any(abs(fit.x) >= bounds - 0.1):
            raise ValueError(
                "Correction too large. Verify the pivot, rail direction and table height."
            )
        return fit.x

    if metric:
        vertical = 1000 * (observed[:, 2] - points[:, 2])
        if abs(np.median(vertical)) > 16:
            raise ValueError(
                f"Camera tip is {abs(np.median(vertical)):.0f} mm {'above' if np.median(vertical) > 0 else 'below'} the model (median). "
                "A base shift cannot fix height. Verify table drop and arm joint zeros."
            )
    initial = optimize(slice(None), np.zeros(3))
    initial_px, initial_mm = errors(initial)
    mask = (initial_px < 12) & (initial_mm < 22)
    if mask.sum() < max(MIN_MATCHES, 0.75 * len(observations)):
        raise ValueError(
            "Poses disagree. Check finger visibility, base drop and joint calibration."
        )
    spread = np.ptp(points[mask], axis=0)
    if spread[0] < 0.055 or spread[1] < 0.115 or spread[2] < 0.043:
        raise ValueError(
            "Not enough independent viewpoints. Keep both sides and heights visible."
        )
    solution = optimize(mask, initial)
    before, before_mm = (v[mask] for v in errors([0, 0, 0]))
    after, after_mm = (v[mask] for v in errors(solution))
    # Leave one pose out at a time. A bad yaw fit often looks good at the center.
    held = []
    held_mm = []
    for row in np.flatnonzero(mask):
        subset = mask.copy()
        subset[row] = False
        test = optimize(subset, solution)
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
    if np.median(held) > 6 or max(held) > 13 or np.median(after) > 5:
        raise ValueError(
            "Cross-check failed. A single base correction cannot explain the measured offsets."
        )
    if np.median(before) < 4:
        raise ValueError(
            "Alignment already agrees within 4 px. Kept current measurements."
        )
    if np.median(held) > 0.7 * np.median(before):
        raise ValueError(
            "Too little improvement on independent poses. Kept current measurements."
        )
    dx, dy, yaw = solution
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
        )
    return updated, report
