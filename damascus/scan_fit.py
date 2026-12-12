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


def path_check(start, workspace, projection):
    q = np.asarray(start, dtype=float)
    if q.shape != (5,) or not np.isfinite(q).all():
        raise ValueError("Invalid measured start pose.")
    # A stop during the extended wrist roll leaves lift above the usual
    # start range. Only admit that known corridor. Check the entire new
    # segment to Front against the same clearance and joint tests below.
    extended = (
        np.max(abs(q[:4] - POSES[5][1][:4])) < 4
        # Accept measured starts from the old positive roll for recovery.
        # No new goal goes beyond 55 degrees.
        and MIN_START_ROLL < q[4] < 149
    )
    if not extended and not (
        np.all(q > [-28, -56, -46, -40, MIN_START_ROLL])
        and np.all(q < [43, 59, 42, 79, 152])
    ):
        raise ValueError(
            "Start in a raised, forward-facing pose with the gripper clear of the table."
        )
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
            f"Only {len(observations)} reliable poses. Need at least {MIN_MATCHES}. Check lighting and the pad view."
        )
    points = np.array([tool(pose)[:3, 3] for pose, _ in observations])
    pixels = np.array([point for _, point in observations])
    if not np.isfinite(points).all() or not np.isfinite(pixels).all():
        raise ValueError("Invalid pose observations.")
    bounds = np.array([85.0, 85.0, 14.0])

    def errors(delta):
        return project(projection, adjust(points, workspace, delta))[0] - pixels

    def optimize(rows, seed):
        fit = least_squares(
            lambda d: errors(d)[rows].ravel(),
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

    initial = optimize(slice(None), np.zeros(3))
    mask = np.linalg.norm(errors(initial), axis=1) < 12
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
    before = np.linalg.norm(errors([0, 0, 0])[mask], axis=1)
    after = np.linalg.norm(errors(solution)[mask], axis=1)
    # Leave one pose out at a time. A bad yaw fit often looks good at the center.
    held = []
    for row in np.flatnonzero(mask):
        subset = mask.copy()
        subset[row] = False
        test = optimize(subset, solution)
        held.append(np.linalg.norm(errors(test)[row]))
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
    return updated, {
        "used": int(mask.sum()),
        "before": round(float(np.median(before)), 1),
        "after": round(float(np.median(after)), 1),
        "held": round(float(np.median(held)), 1),
        "worst": round(float(max(held)), 1),
        "forward": updated.forward,
        "right": updated.right,
        "yaw": updated.yaw,
    }
