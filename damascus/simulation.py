"""Deterministic block-and-tray fixture. Always labeled. Never opens serial ports."""

from functools import lru_cache
import numpy as np
from scipy.optimize import least_squares
from .policy import HOME, Observation, tool, BOUNDS
from .workspace import Workspace, PIVOT_X

TIMELINE = [
    (0, HOME),
    (1.8, [30, -25, 50, 60, 0, 72]),
    (2.4, [30, -25, 50, 60, 0, 18]),
    (4, [30, -25, 17, 60, 0, 18]),
    (6, [-34, -25, 17, 60, 0, 18]),
    (7.4, [-34, -25, 46, 60, 0, 18]),
    (8, [-34, -25, 46, 60, 0, 72]),
    (9.5, [-34, -25, 17, 60, 0, 72]),
]
END = TIMELINE[-1][0]
BLOCK = tool(TIMELINE[1][1])[:3, 3]
TRAY = tool(TIMELINE[5][1])[:3, 3]


def vertical_pose(pan, radius, z, grip):
    """Solve a downward-looking wrist pose in the SO-101 shoulder plane."""

    def position(q):
        shoulder, elbow = q
        wrist = 90 - shoulder - elbow
        return [pan, shoulder, elbow, wrist, 0, grip]

    def error(q):
        xyz = tool(position(q))[:3, 3]
        return [np.hypot(xyz[0] - PIVOT_X, xyz[1]) - radius, xyz[2] - z]

    result = least_squares(
        error, [45, 18], bounds=np.rad2deg(BOUNDS[:, 1:3]), gtol=1.0e-10, max_nfev=22
    )
    pose = position(result.x)
    q = np.deg2rad(pose[:5])
    if (
        np.linalg.norm(result.fun) > 0.002
        or np.any(q < BOUNDS[0])
        or np.any(q > BOUNDS[1])
    ):
        return None
    return pose


def reachability(cloud):
    """Geometric screen for a vertical approach, with no connection to the motors."""
    states = []
    for part in np.split(cloud, 2):
        x, y, z = np.median(part, axis=0)
        x -= PIVOT_X
        states.append(
            vertical_pose(-np.rad2deg(np.arctan2(y, x)), np.hypot(x, y), z, 50)
            is not None
        )
    return states


@lru_cache(maxsize=8)
def layout(height=0):
    if height == 0:
        return TIMELINE, BLOCK, TRAY, 0.0
    floor = Workspace(height).z

    def waypoint(pan, z, grip):
        return vertical_pose(pan, 0.185, floor + z, grip)

    above = min(0.128, 0.076 + height / 1000)
    poses = [
        waypoint(30, above, 72),
        waypoint(30, 0.018, 72),
        waypoint(30, 0.018, 18),
        waypoint(30, above, 18),
        waypoint(-34, above, 18),
        waypoint(-34, 0.024, 18),
        waypoint(-34, 0.024, 72),
        waypoint(-34, above, 72),
    ]
    if any(pose is None for pose in poses):
        return layout(0)
    timeline = [(stamp, pose) for (stamp, _), pose in zip(TIMELINE, poses, strict=True)]
    return timeline, tool(poses[1])[:3, 3], tool(poses[5])[:3, 3], floor


def pose_at(t, height=0):
    timeline = layout(height)[0]
    for (a, start), (b, end) in zip(timeline, timeline[1:]):
        if t < b:
            u = max(0, (t - a) / (b - a))
            u = u * u * (3 - 2 * u)
            return ((1 - u) * np.array(start) + u * np.array(end)).tolist()
    return timeline[-1][1].copy()


def box(center, size, count):
    rng = np.random.default_rng(214)
    points = rng.uniform(-0.5, 0.5, (count, 3))
    points[np.arange(count), rng.integers(0, 3, count)] = rng.choice([-0.5, 0.5], count)
    return (points * size + center).astype("f")


def block_at(t, pose, height=0):
    _, block, tray, floor = layout(height)
    if t < 2.1:
        return block
    if t > 7.7:
        return [*tray[:2], floor + 0.024]
    return tool(pose)[:3, 3]


def observe(t, height=0):
    _, _, tray, floor = layout(height)
    pose = pose_at(t, height)
    center = block_at(t, pose, height)
    pts = [
        box(center, [0.036] * 3, 800),
        box([*tray[:2], floor + 0.004], [0.115, 0.10, 0.008], 448),
    ]
    for sign in (-1, 1):
        pts.extend(
            [
                box(
                    [tray[0] + sign * 0.055, tray[1], floor + 0.012],
                    [0.005, 0.1, 0.024],
                    200,
                ),
                box(
                    [tray[0], tray[1] + sign * 0.048, floor + 0.012],
                    [0.115, 0.005, 0.024],
                    200,
                ),
            ]
        )
    return Observation(pose, np.concatenate(pts), pose[-1] > 38, t)
